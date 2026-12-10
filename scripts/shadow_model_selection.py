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
import json
import sys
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
    simulate_current_selection,
)
from ml_contract import CONTRACT_VERSION  # noqa: E402

CERTIFIED = "CERTIFIED"
LEGACY_UNCERTIFIED = "LEGACY_UNCERTIFIED"
NO_USABLE_MODEL = "NO_USABLE_MODEL"
UNVERIFIED = "UNVERIFIED_COMPATIBILITA"

MODEL_DIR = PROJECT_ROOT / "mobile" / "models"
MANIFEST_REGISTRY_DIR = PROJECT_ROOT / "models" / "registry"


def _sort_key(a) -> tuple:
    """Ordinamento deterministico: mtime desc, poi nome asc."""
    return (-Path(a.path).stat().st_mtime, Path(a.path).name)


def contract_select(model_dir: Path = MODEL_DIR) -> dict:
    """Selettore NUOVO basato sul contratto D1 (shadow: non modifica nulla).

    Riusa audit_artifact (classificazione D1 + compatibilita' consumatore):
    nessuna regola replicata.
    """
    artifacts = [
        audit_artifact(p)
        for pattern in ("*.pkl", "*.pth")
        for p in sorted(model_dir.glob(pattern))
    ]
    sel = simulate_current_selection(model_dir)
    # il model.joblib del registry del selettore e' un candidato reale
    if sel["via_registry"]:
        reg_audit = audit_artifact(Path(sel["via_registry"]))
        if not any(a.path == reg_audit.path for a in artifacts):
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
        chosen = sorted(certified, key=_sort_key)[0]
        stato = CERTIFIED
        motivo = "bundle conforme al contratto D1"
        if chosen.compatibilita_predict_live != COMPAT_SI:
            motivo += (
                "; NB: non caricabile dal consumatore ATTUALE (predict_live): "
                "l'adozione reale richiede la migrazione del consumatore "
                "(passo D2 successivo), qui si valuta solo lo stato obbiettivo"
            )
    elif legacy_usabili:
        chosen = sorted(legacy_usabili, key=_sort_key)[0]
        stato = LEGACY_UNCERTIFIED
        motivo = (
            "nessun bundle conforme: POLITICA TRANSITORIA esplicita — "
            "modello legacy compatibile col consumatore effettivo, non "
            "certificato dal contratto"
        )
    elif non_verificate:
        chosen = sorted(non_verificate, key=_sort_key)[0]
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
        "stato": stato,
        "motivo": motivo,
        "candidati": [asdict(a) for a in artifacts],
        "policy": (
            "1) CERTIFIED piu' recente (mtime desc, tie-break nome); "
            "2) LEGACY_UNCERTIFIED compatibile (transitorio); "
            "3) NON_VERIFICATA piu' recente; 4) NO_USABLE_MODEL"
        ),
    }


def build_comparison(
    model_dir: Path = MODEL_DIR,
    registry_dir: Path = MANIFEST_REGISTRY_DIR,
) -> dict:
    """Confronto PRIMA (selezione attuale) / DOPO (contratto, shadow)."""
    attuale = simulate_current_selection(model_dir)
    nuova = contract_select(model_dir)
    attuale_audit = (
        audit_artifact(Path(attuale["selezionato"]))
        if attuale["selezionato"] else None
    )
    # stato della selezione attuale secondo la classificazione dell'audit
    if attuale_audit is None:
        attuale_stato = NO_USABLE_MODEL
    elif attuale_audit.conformita_d1 == CERTIFIED:
        attuale_stato = CERTIFIED
    else:
        attuale_stato = LEGACY_UNCERTIFIED

    divergenza = attuale["selezionato"] != nuova["selezionato"]
    return {
        "modalita": "SHADOW: confronto prima/dopo, NESSUNA modifica runtime",
        "contratto": CONTRACT_VERSION,
        "generato_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prima_selezione_attuale": {
            **attuale,
            "stato": attuale_stato,
            "compatibilita_consumatore_effettivo": (
                attuale_audit.compatibilita_predict_live
                if attuale_audit else COMPAT_NO
            ),
        },
        "dopo_selezione_contratto": nuova,
        "divergenza": divergenza,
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
    args = parser.parse_args(argv)
    rep = build_comparison(Path(args.model_dir), Path(args.registry_dir))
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
