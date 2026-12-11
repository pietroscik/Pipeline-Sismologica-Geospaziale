#!/usr/bin/env python3
"""Selezione del modello in SHADOW MODE (Fase D2 — nessun cambiamento
comportamentale).

Esegue IN PARALLELO, senza toccare il runtime:
- la selezione ATTUALE di nightly_job.select_model (replicata fedelmente:
  registry xgboost/current/model.joblib -> fallback mtime), riusando la
  simulazione dell'audit D2;
- la selezione NUOVA basata sul contratto D1 (selettore deterministico e
  tracciabile).

e produce un confronto PRIMA/DOPO verificabile: per ogni run si sa cosa
seleziona oggi il sistema e cosa selezionerebbe il contratto, con stato
esplicito e motivazione. Il job notturno NON viene modificato: questo
strumento serve a congelare la comparazione prima di qualsiasi adozione.

Selettore contratto (deterministico, documentato in docs/CONTRATTO_ML.md):
1. tra i bundle CERTIFIED (conformi D1): il piu' recente per mtime
   (tie-break lessicografico sul nome, totalmente deterministico);
2. altrimenti, per POLITICA TRANSITORIA esplicita, il piu' recente artefatto
   LEGACY_UNCERTIFIED con compatibilita' SI col consumatore effettivo;
3. altrimenti il piu' recente NON_VERIFICATA -> UNVERIFIED_COMPATIBILITA;
4. altrimenti NO_USABLE_MODEL.

NOTA critica: un bundle CERTIFIED non e' caricabile dal consumatore ATTUALE
(predict_live non gestisce i bundle dict): la sua selezione da parte del
contratto e' corretta come STATO OBBIETTIVO, ma l'adozione reale richiedera'
anche la migrazione del consumatore (passo D2 successivo). Per questo il
report espone SEMPRE la compatibilita' con entrambi i consumatori, senza
mai fondere conformita' D1 e compatibilita' runtime.

Uso:
    python scripts/shadow_model_selection.py             # confronto stdout
    python scripts/shadow_model_selection.py --json out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from audit_ml_deployment import (  # noqa: E402
    COMPAT_NO,
    COMPAT_SI,
    NON_VERIFICATA,
    audit_artifact,
    audit_manifest_registry,
    continuity_audit,
    deployment_state_for,
    simulate_current_selection,
)
from ml_contract import CONTRACT_VERSION  # noqa: E402

CERTIFIED = "CERTIFIED"
LEGACY_UNCERTIFIED = "LEGACY_UNCERTIFIED"
NO_USABLE_MODEL = "NO_USABLE_MODEL"
UNVERIFIED = "UNVERIFIED_COMPATIBILITA"

MODEL_DIR = PROJECT_ROOT / "mobile" / "models"
MANIFEST_REGISTRY_DIR = PROJECT_ROOT / "models" / "registry"

# versione della POLICY di selezione del selettore contratto (tracciata in
# ogni osservazione shadow: cambia solo con motivazione documentata)
POLICY_VERSION = "d2-shadow-1"


def _mtime_of(path: str, errori: list[str]) -> float:
    """mtime tollerante: un file rimosso prima dell'ordinamento NON
    interrompe la selezione (viene registrato e ordinato per nome)."""
    try:
        import os

        return os.stat(path).st_mtime
    except OSError as exc:
        errori.append(f"stat fallito durante l'ordinamento ({path}): {exc}")
        return 0.0


def _sort_key(a, errori: list[str]) -> tuple:
    """Ordinamento deterministico: mtime desc, poi nome asc."""
    return (-_mtime_of(a.path, errori), Path(a.path).name)


def _sha256(path: str | None, errori: list[str] | None = None) -> str | None:
    """SHA-256 dell'artefatto selezionato con verifica di stabilita' sul
    DESCRIPTOR EFFETTIVAMENTE LETTO.

    - apre il file UNA volta sola e calcola l'hash leggendo quel descriptor
      (nessuna riapertura del percorso);
    - `os.fstat()` PRIMA e DOPO la lettura sullo stesso fd: confronta
      st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns;
    - se i metadati cambiano (inclusa una sostituzione same-size con
      timestamp ripristinato: ctime_ns/ino lo rivelano), l'hash NON viene
      dichiarato e l'errore e' registrato;
    - nessuna eccezione non gestita per file rimossi o illeggibili.

    NOTA esplicita: l'hash certifica i BYTE letti in questo snapshot, NON
    che siano gli stessi classificati da audit_artifact() (audit e hash
    leggono in istanti diversi). La garanzia di identita' audit<->hash
    richiederebbe di legare entrambi allo stesso fd/snapshot: distinzione
    dichiarata, non assunta.
    """
    err = errori if errori is not None else []
    if not path:
        return None
    import os

    try:
        f = open(path, "rb")
    except OSError as exc:
        err.append(f"sha256: apertura fallita ({path}): {exc}")
        return None
    with f:
        try:
            before = os.fstat(f.fileno())
        except OSError as exc:
            err.append(f"sha256: fstat iniziale fallito ({path}): {exc}")
            return None
        h = hashlib.sha256()
        try:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        except OSError as exc:
            err.append(f"sha256: lettura fallita ({path}): {exc}")
            return None
        try:
            after = os.fstat(f.fileno())
        except OSError as exc:
            err.append(f"sha256: fstat finale fallito ({path}): {exc}")
            return None
    keys = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    changed = [k for k in keys if getattr(before, k) != getattr(after, k)]
    if changed:
        err.append(
            f"sha256: artefatto MODIFICATO durante l'hash ({path}): "
            f"metadati cambiati {changed} — hash non dichiarato"
        )
        return None
    return h.hexdigest()


def _safe_audit(path: Path, errori: list[str]) -> object | None:
    """audit_artifact tollerante: un file rimosso/modificato durante la
    scansione viene registrato tra gli errori, senza interrompere."""
    try:
        return audit_artifact(path)
    except FileNotFoundError:
        errori.append(f"artefatto rimosso durante la scansione: {path}")
    except OSError as exc:
        errori.append(f"errore di lettura {path}: {exc}")
    return None


def contract_select(model_dir: Path = MODEL_DIR) -> dict:
    """Selettore NUOVO basato sul contratto D1 (shadow: non modifica nulla).

    Riusa audit_artifact (classificazione D1 + compatibilita' consumatore):
    nessuna regola replicata.
    """
    errori_lettura: list[str] = []
    artifacts = [
        a
        for pattern in ("*.pkl", "*.pth")
        for p in sorted(model_dir.glob(pattern))
        if (a := _safe_audit(p, errori_lettura)) is not None
    ]
    sel = simulate_current_selection(model_dir)
    # il model.joblib del registry del selettore e' un candidato reale
    if sel["via_registry"]:
        reg_audit = _safe_audit(Path(sel["via_registry"]), errori_lettura)
        if reg_audit is not None and not any(a.path == reg_audit.path for a in artifacts):
            artifacts.append(reg_audit)

    # CERTIFIED = conformita' D1 (NON vincolata alla compatibilita' col
    # consumatore attuale: la compatibilita' e' riportata separatamente)
    certified = [a for a in artifacts if a.conformita_d1 == CERTIFIED]
    legacy_usabili = [
        a for a in artifacts
        if a.conformita_d1 == LEGACY_UNCERTIFIED
        and a.compatibilita_predict_live == COMPAT_SI
    ]
    non_verificate = [
        a for a in artifacts
        if a.compatibilita_predict_live == NON_VERIFICATA
    ]

    if certified:
        chosen = sorted(
            certified, key=lambda a: _sort_key(a, errori_lettura)
        )[0]
        stato = CERTIFIED
        motivo = "bundle conforme al contratto D1"
        if chosen.compatibilita_predict_live != COMPAT_SI:
            motivo += (
                "; NB: non caricabile dal consumatore ATTUALE (predict_live): "
                "l'adozione reale richiede la migrazione del consumatore "
                "(passo D2 successivo), qui si valuta solo lo stato obbiettivo"
            )
    elif legacy_usabili:
        chosen = sorted(
            legacy_usabili, key=lambda a: _sort_key(a, errori_lettura)
        )[0]
        stato = LEGACY_UNCERTIFIED
        motivo = (
            "nessun bundle conforme: POLITICA TRANSITORIA esplicita — "
            "modello legacy compatibile col consumatore effettivo, non "
            "certificato dal contratto"
        )
    elif non_verificate:
        chosen = sorted(
            non_verificate, key=lambda a: _sort_key(a, errori_lettura)
        )[0]
        stato = UNVERIFIED
        motivo = (
            "solo artefatti a compatibilita' NON verificata (es. .pth): "
            "richiede verifica controllata col percorso PyTorch"
        )
    else:
        chosen, stato, motivo = None, NO_USABLE_MODEL, (
            "nessun modello con utilizzabilita' dimostrata ne' "
            "incertezza dichiarabile (nessun candidato o incompatibilita' "
            "verificata)"
        )
    return {
        "selezionato": chosen.path if chosen else None,
        "sha256": _sha256(chosen.path if chosen else None, errori_lettura),
        "stato": stato,
        "motivo": motivo,
        "candidati": [asdict(a) for a in artifacts],
        "errori_lettura": errori_lettura,
        "policy": (
            "1) CERTIFIED piu' recente (mtime desc, tie-break nome); "
            "2) LEGACY_UNCERTIFIED compatibile (transitorio); "
            "3) NON_VERIFICATA piu' recente; 4) NO_USABLE_MODEL"
        ),
        "policy_version": POLICY_VERSION,
    }


def build_comparison(
    model_dir: Path = MODEL_DIR,
    registry_dir: Path = MANIFEST_REGISTRY_DIR,
) -> dict:
    """Confronto PRIMA (selezione attuale) / DOPO (contratto, shadow)."""
    attuale = simulate_current_selection(model_dir)
    nuova = contract_select(model_dir)
    errori: list[str] = list(nuova.get("errori_lettura", []))
    attuale_audit = (
        _safe_audit(Path(attuale["selezionato"]), errori)
        if attuale["selezionato"] else None
    )
    # stato della selezione attuale: REGOLA CANONICA dell'audit D2
    # (quattro stati distinti, mai accorpati in LEGACY_UNCERTIFIED)
    attuale_stato = deployment_state_for(attuale_audit)
    attuale_stato_d1 = (
        attuale_audit.conformita_d1 if attuale_audit else NO_USABLE_MODEL
    )

    divergenza_artefatto = attuale["selezionato"] != nuova["selezionato"]
    divergenza_stato = attuale_stato != nuova["stato"]
    return {
        "modalita": "SHADOW: confronto prima/dopo, NESSUNA modifica runtime",
        "contratto": CONTRACT_VERSION,
        "generato_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prima_selezione_attuale": {
            **attuale,
            "stato": attuale_stato,
            "stato_conformita_d1": attuale_stato_d1,
            "sha256": _sha256(attuale["selezionato"], errori),
            "compatibilita_consumatore_effettivo": (
                attuale_audit.compatibilita_predict_live
                if attuale_audit else COMPAT_NO
            ),
        },
        "dopo_selezione_contratto": nuova,
        "divergenza": divergenza_artefatto,
        "divergenza_artefatto": divergenza_artefatto,
        "divergenza_stato": divergenza_stato,
        "errori_lettura": errori,
        "nota": (
            "Divergenza attesa nella transizione: la selezione attuale non "
            "considera il contratto. L'adozione avverra' solo dopo "
            "confronto prolungato e dimostrazione di continuita' delle "
            "elaborazioni e dei report che dipendono dagli artefatti."
        ),
        "continuita_misurata": continuity_audit(),
        "manifest_registry": audit_manifest_registry(registry_dir),
    }


def _print_comparison(rep: dict) -> None:
    print(f"Selezione modello — SHADOW MODE (contratto {rep['contratto']})")
    print(f"Generato: {rep['generato_utc']}")
    print(rep["modalita"])
    print()
    prima = rep["prima_selezione_attuale"]
    print("PRIMA (selezione attuale, fedele a select_model):")
    print(f"  selezionato: {prima['selezionato'] or 'NESSUNO'}")
    print(f"  stato: {prima['stato']}")
    print(f"  compat. consumatore effettivo: {prima['compatibilita_consumatore_effettivo']}")
    dopo = rep["dopo_selezione_contratto"]
    print("DOPO (selettore contratto D1, shadow):")
    print(f"  selezionato: {dopo['selezionato'] or 'NESSUNO'}")
    print(f"  stato: {dopo['stato']}")
    print(f"  motivo: {dopo['motivo']}")
    print(f"  policy: {dopo['policy']}")
    print()
    print(f"DIVERGENZA: {'SI' if rep['divergenza'] else 'NO'}")
    print(rep["nota"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH", help="scrivi il report JSON su PATH")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--registry-dir", default=str(MANIFEST_REGISTRY_DIR))
    parser.add_argument(
        "--log-jsonl", metavar="PATH",
        help="SHADOW EXECUTION: append-only di una riga JSON per run "
        "(osservazione persistente, senza interferire col job operativo)",
    )
    args = parser.parse_args(argv)
    rep = build_comparison(Path(args.model_dir), Path(args.registry_dir))
    if args.log_jsonl:
        record = {
            "run_id": uuid.uuid4().hex,
            "timestamp_utc": rep["generato_utc"],
            "contratto": rep["contratto"],
            "policy_version": rep["dopo_selezione_contratto"]["policy_version"],
            "selezione_legacy": rep["prima_selezione_attuale"]["selezionato"],
            "selezione_legacy_sha256": rep["prima_selezione_attuale"]["sha256"],
            "selezione_legacy_stato": rep["prima_selezione_attuale"]["stato"],
            "selezione_contratto": rep["dopo_selezione_contratto"]["selezionato"],
            "selezione_contratto_sha256": rep["dopo_selezione_contratto"]["sha256"],
            "stato_d1": rep["dopo_selezione_contratto"]["stato"],
            "compatibilita_consumatore_effettivo": (
                next(
                    (
                        c["compatibilita_predict_live"]
                        for c in rep["dopo_selezione_contratto"]["candidati"]
                        if rep["dopo_selezione_contratto"]["selezionato"]
                        and c["path"] == rep["dopo_selezione_contratto"]["selezionato"]
                    ),
                    None,
                )
            ),
            "divergenza_artefatto": rep["divergenza_artefatto"],
            "divergenza_stato": rep["divergenza_stato"],
            "motivo": rep["dopo_selezione_contratto"]["motivo"],
            "errori": rep["errori_lettura"],
        }
        with open(args.log_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Osservazione shadow appesa a: {args.log_jsonl}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Report JSON scritto in: {args.json}")
    else:
        _print_comparison(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
