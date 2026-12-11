#!/usr/bin/env python3
"""Audit D2 della deployment ML (STRETTAMENTE READ-ONLY, nessun cambiamento
comportamentale).

Fedele al codice corrente, ricostruisce la catena EFFETTIVA:
    nightly_job.py -> select_model() -> predict_live.py  (percorsO LEGACY)
e la distingue dall'inferenza STANDARD:
    predict_risk.py -> load_artifact() -> bundle D1.

Per ogni artefatto riporta SEPARATAMENTE:
- conformita' al contratto D1 (validate_bundle di src/ml_contract.py);
- compatibilita' con il consumatore legacy (predict_live.py: joblib.load +
  ramo xgboost / predict_proba);
- compatibilita' con l'inferenza standard (predict_risk.load_artifact:
  bundle dict con chiavi obbligatorie);
- compatibilita' semantica feature/preprocessing (NON verificabile
  staticamente: dichiarata NON_VERIFICATA, non assunta).

La selezione simulata replica ESATTAMENTE la risoluzione di
select_model(): get_model_manager("xgboost") -> models_dir
<model_dir>/xgboost -> load_model("current") ->
<xmodel_dir>/xgboost/current/model.joblib; fallback: .pkl/.pth piu'
recente per mtime in <model_dir>.

Tre REGISTRI DISTINTI (mai confusi):
- registry locale del selettore: mobile/models/xgboost/current/model.joblib;
- manifest JSON non operativo: models/registry/*.json;
- tracking MLflow: mlflow.db (nessun job lo consulta).

Stati operativi:
- CERTIFIED            il modello SELEZIONATO dal percorso effettivo e'
                      conforme D1 e caricabile dai consumatori;
- LEGACY_UNCERTIFIED   esiste un modello SELEZIONATO caricabile dal
                      consumatore legacy ma NON conforme al contratto D1
                      (policy transitoria esplicita);
- NO_USABLE_MODEL      nessun modello selezionabile, oppure selezionato con
                      INCOMPATIBILITA' VERIFICATA (COMPAT_NO) col consumatore
                      effettivo;
- UNVERIFIED_COMPATIBILITA
                      modello selezionato la cui compatibilita' NON e' stata
                      verificata (es. .pth: richiede verifica controllata col
                      percorso PyTorch): incertezza dichiarata, mai
                      presentata come incompatibilita' accertata.

La continuita' del monitoraggio NON e' dichiarata garantita: il codice
attuale di nightly_job.py prevede sys.exit(1) in piu' punti (vedi
'continuita_misurata' nel report); la continuita' senza previsione ML e'
un REQUISITO FUTURO della D2, non una proprieta' dello stato attuale.

Uso:
    python scripts/audit_ml_deployment.py               # report tabellare
    python scripts/audit_ml_deployment.py --json out.json

NOTA su "read-only": l'audit non modifica intenzionalmente NESSUN file del
repository. L'ispezione usa pero' joblib.load (deserializzazione pickle):
NON e' un'operazione sicura su artefatti non fidati (la deserializzazione
puo' eseguire codice). L'audit presuppone che i file analizzati siano
artefatti FIDATI prodotti dalla pipeline stessa: non e' uno strumento di
ispezione sicura di pickle arbitrari.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_contract import (  # noqa: E402
    CONTRACT_VERSION,
    validate_bundle,
)

MODEL_DIR = PROJECT_ROOT / "mobile" / "models"
MANIFEST_REGISTRY_DIR = PROJECT_ROOT / "models" / "registry"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

# il selettore attuale (nightly_job.select_model) usa QUESTO model_type
SELECTOR_MODEL_TYPE = "xgboost"

CERTIFIED = "CERTIFIED"
LEGACY_UNCERTIFIED = "LEGACY_UNCERTIFIED"
NO_USABLE_MODEL = "NO_USABLE_MODEL"
# compatibilita' NON verificata (es. .pth): incertezza, NON incompatibilita'
# accertata — semantica distinta sia da COMPAT_SI sia da COMPAT_NO
DEPLOYMENT_UNVERIFIED = "UNVERIFIED_COMPATIBILITA"

NON_VERIFICATA = "NON_VERIFICATA"
COMPAT_SI = "SI"
COMPAT_NO = "NO"


@dataclass
class ArtifactAudit:
    path: str
    conformita_d1: str                 # CERTIFIED / LEGACY_UNCERTIFIED
    motivo_d1: str
    # tri-state: SI / NO / NON_VERIFICATA (mai True/False impliciti)
    compatibilita_predict_live: str    # consumatore EFFETTIVO (legacy)
    compatibilita_predict_risk: bool   # inferenza STANDARD (bundle D1)
    compatibilita_semantica: str       # NON_VERIFICATA (statica)
    consumatore_effettivo: str         # "predict_live.py" (via nightly_job)
    dettagli: list[str] = field(default_factory=list)
    mtime: str = ""


def _load_quietly(path: Path) -> tuple[Any, str | None]:
    import joblib

    try:
        return joblib.load(path), None
    except Exception as exc:  # noqa: BLE001
        return None, f"caricamento joblib fallito: {exc}"


def _legacy_consumer_compat(obj: Any, suffix: str) -> tuple[str, list[str]]:
    """Compatibilita' con predict_live.py (il consumatore chiamato da
    nightly_job), con il CRITERIO ESATTO del runtime.

    predict_live.py: model = joblib.load(.pkl); poi
        if "xgboost" in str(type(model)).lower():  -> DMatrix predict
        else:                                      -> model.predict_proba(...)
    Riproduciamo ESATTAMENTE questo criterio (str(type(model)), NON il solo
    __name__): un oggetto col nome 'Booster' ma senza 'xgboost' in
    str(type(...)) NON e' riconosciuto dal runtime e cade nel ramo
    predict_proba. .pth: NON verificabile staticamente (torch.load +
    load_state_dict su SeismicTransformer richiedono esecuzione).
    """
    notes: list[str] = []
    if suffix == ".pth":
        notes.append(
            ".pth: ramo Transformer di predict_live (torch.load + "
            "load_state_dict): compatibilita' NON verificabile staticamente "
            "(richiede esecuzione)"
        )
        return NON_VERIFICATA, notes
    # criterio runtime ESATTO: str(type(model)), non il solo nome della classe
    if "xgboost" in str(type(obj)).lower():
        notes.append(
            "str(type(model)) contiene 'xgboost' (criterio runtime esatto): "
            "ramo xgboost di predict_live (model.predict(xgb.DMatrix))"
        )
        return COMPAT_SI, notes
    if hasattr(obj, "predict_proba"):
        notes.append(
            "oggetto con predict_proba: ramo else di predict_live "
            "(model.predict_proba(X_latest)[0, 1])"
        )
        return COMPAT_SI, notes
    if isinstance(obj, dict):
        notes.append(
            "bundle DICT: predict_live NON lo gestisce (il runtime chiama "
            "predict/predict_proba sul dict, che non li espone); richiede il "
            "consumatore standard predict_risk.py"
        )
        return COMPAT_NO, notes
    notes.append(
        f"str(type(model))='{str(type(obj))}' senza 'xgboost' e senza "
        "predict_proba: il ramo else di predict_live solleverebbe AttributeError"
    )
    return COMPAT_NO, notes


def _standard_consumer_compat(obj: Any) -> tuple[bool, list[str]]:
    """Compatibilita' con predict_risk.load_artifact (inferenza standard):
    bundle dict con model_type/model/feature_names/threshold."""
    if not isinstance(obj, dict):
        return False, [
            "non e' un bundle dict: load_artifact di predict_risk.py "
            "lo rifiuterebbe (ValueError 'non standardizzato')"
        ]
    missing = {
        "model_type", "model", "feature_names", "threshold",
    } - set(obj.keys())
    if missing:
        return False, [f"bundle dict ma chiavi mancanti per load_artifact: {sorted(missing)}"]
    return True, ["bundle dict con chiavi di load_artifact presenti"]


def audit_artifact(path: Path) -> ArtifactAudit:
    """Classifica UN artefatto contro D1 e i due consumatori (read-only)."""
    mtime = datetime.fromtimestamp(
        path.stat().st_mtime, tz=timezone.utc
    ).isoformat(timespec="seconds")
    suffix = path.suffix.lower()
    dettagli: list[str] = []
    # .pth PRIMA di qualunque joblib.load: il runtime effettivo usa il
    # percorso PyTorch (torch.load + load_state_dict), non joblib. Il
    # fallimento di joblib NON e' prova di incompatibilita' runtime: per i
    # .pth l'audit statico non dichiara ne' compatibilita' ne'
    # incompatibilita' (NON_VERIFICATA), qualunque sia l'esito di un
    # caricatore diverso da quello runtime.
    if suffix == ".pth":
        note = (
            ".pth: il runtime effettivo usa torch.load + load_state_dict su "
            "SeismicTransformer; la compatibilita' richiede una verifica "
            "controllata con il percorso PyTorch effettivo (NON statica). "
            "Conformita' D1: non e' un bundle del contratto."
        )
        return ArtifactAudit(
            path=str(path), conformita_d1=LEGACY_UNCERTIFIED,
            motivo_d1=(
                "artefatto .pth (Transformer): fuori dal contratto bundle D1 "
                "e non ispezionabile con joblib senza attribuire "
                "incompatibilita' runtime"
            ),
            compatibilita_predict_live=NON_VERIFICATA,
            compatibilita_predict_risk=False,
            compatibilita_semantica=NON_VERIFICATA,
            consumatore_effettivo="predict_live.py",
            dettagli=[note], mtime=mtime,
        )
    obj, err = _load_quietly(path)
    if err is not None:
        return ArtifactAudit(
            path=str(path), conformita_d1=LEGACY_UNCERTIFIED,
            motivo_d1=err, compatibilita_predict_live=COMPAT_NO,
            compatibilita_predict_risk=False,
            compatibilita_semantica=NON_VERIFICATA,
            consumatore_effettivo="predict_live.py",
            dettagli=[err], mtime=mtime,
        )

    legacy_ok, legacy_notes = _legacy_consumer_compat(obj, suffix)
    std_ok, std_notes = _standard_consumer_compat(obj)
    dettagli.extend(legacy_notes)
    dettagli.extend(std_notes)

    if isinstance(obj, dict):
        rep = validate_bundle(obj)
        if rep.ok:
            conformita, motivo = CERTIFIED, f"conforme al contratto {CONTRACT_VERSION}"
        else:
            conformita = LEGACY_UNCERTIFIED
            motivo = "bundle dict NON conforme al contratto D1"
            dettagli.extend(f"E: {e}" for e in rep.errors)
    else:
        conformita = LEGACY_UNCERTIFIED
        motivo = (
            f"oggetto {type(obj).__name__} non bundle: pre-data packaging "
            "PR #49 (nessun scaler/feature_names/threshold/contract_version)"
        )

    return ArtifactAudit(
        path=str(path), conformita_d1=conformita, motivo_d1=motivo,
        compatibilita_predict_live=legacy_ok,
        compatibilita_predict_risk=std_ok,
        compatibilita_semantica=NON_VERIFICATA,
        consumatore_effettivo="predict_live.py",
        dettagli=dettagli, mtime=mtime,
    )


def audit_manifest_registry(registry_dir: Path = MANIFEST_REGISTRY_DIR) -> list[dict]:
    """Manifest JSON (models/registry): NON operativo per il selettore
    (select_model usa il registry locale xgboost/current), censito a parte
    con portabilita' e coerenza del task."""
    out: list[dict] = []
    for p in sorted(registry_dir.glob("*.json")):
        entry = {
            "path": str(p),
            "ruolo": "manifest NON operativo: il selettore usa "
            "mobile/models/xgboost/current/model.joblib, non questo file",
        }
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            entry["errore"] = str(exc)
            out.append(entry)
            continue
        artifact = meta.get("artifact_path", "")
        entry.update({
            "version": meta.get("version"),
            "model_type": (meta.get("params") or {}).get("model_type"),
            "task": (
                "regressore (mse/rmse) — stack retraining legacy, NON il "
                "classificatore di rischio"
                if "mse" in (meta.get("metrics") or {})
                else "sconosciuto"
            ),
            "artifact_path": artifact,
            "artifact_path_portabile": not (":\\" in artifact or artifact.startswith("/")),
        })
        out.append(entry)
    return out


def simulate_current_selection(model_dir: Path = MODEL_DIR) -> dict:
    """Replica ESATTAMENTE select_model() di nightly_job.py (senza eseguirlo).

    1. get_model_manager("xgboost") -> models_dir = <model_dir>/xgboost
    2. load_model("current") -> <model_dir>/xgboost/current/model.joblib
       (se assente: ValueError del manager -> WARNING e fallback)
    3. fallback: .pkl/.pth piu' recente per mtime in <model_dir>
    """
    selector_dir = model_dir / SELECTOR_MODEL_TYPE
    current_joblib = selector_dir / "current" / "model.joblib"
    sel: dict = {
        "via_registry": None,
        "registry_errore": "",
        "via_fallback_mtime": None,
        "selezionato": None,
    }
    if current_joblib.exists():
        # replica load_model("current"): joblib.load del model.joblib
        obj, err = _load_quietly(current_joblib)
        if err is None:
            sel["via_registry"] = str(current_joblib)
            sel["selezionato"] = str(current_joblib)
        else:
            sel["registry_errore"] = (
                f"registry presente ma non caricabile: {err}"
            )
    else:
        sel["registry_errore"] = (
            f"registry del selettore non disponibile: manca {current_joblib} "
            f"(load_model('current') di get_model_manager('{SELECTOR_MODEL_TYPE}') "
            "solleverebbe ValueError)"
        )
    if sel["selezionato"] is None:
        candidates = sorted(model_dir.glob("*.pkl")) + sorted(model_dir.glob("*.pth"))
        if candidates:
            latest = max(candidates, key=lambda p: p.stat().st_mtime)
            sel["via_fallback_mtime"] = str(latest)
            sel["selezionato"] = str(latest)
        else:
            sel["registry_errore"] += "; nessun .pkl/.pth nel fallback mtime"
    return sel


def continuity_audit() -> dict:
    """Comportamento ATTUALE del nightly job: punti di uscita con errore.
    La continuita' senza previsione ML NON e' garantita dal codice attuale."""
    return {
        "job_analizzato": "scripts/nightly_job.py",
        "punti_di_uscita_con_errore": [
            "fase 1 ingestione fallita -> sys.exit(1)",
            "fase 2 select_model() None o percorso inesistente -> sys.exit(1)",
            "fase 3 validate_live_data rifiuta DEMO_DATA_CSV senza "
            "--allow-demo-data -> sys.exit(1)",
            "fase 3 predict_live.py con exit code != 0 -> sys.exit(1)",
        ],
        "dato_di_predizione_attuale": (
            "live_data_csv = DEMO_DATA_CSV (dataset dimostrativo, legacy: "
            "migrazione DuckDB prevista in D2)"
        ),
        "continuita_attuale": (
            "NON GARANTITA: il job termina con errore in caso di ingestione "
            "fallita, modello assente, dati dimostrativi rifiutati o predizione "
            "fallita; le elaborazioni indipendenti NON vengono eseguite dopo "
            "l'uscita anticipata"
        ),
        "continuita_desiderata_d2": (
            "REQUISITO FUTURO D2: l'assenza di un modello utilizzabile non "
            "dovra' interrompere le elaborazioni indipendenti dall'inferenza "
            "(stato esplicito, non eccezione)"
        ),
    }


def deployment_state_for(audit: ArtifactAudit | None) -> str:
    """Regola CANONICA dei quattro stati per un artefatto selezionato.

    Unica implementazione (riusata dalla shadow selection D2): distingue
    incompatibilita' verificata, compatibilita' non verificata, modello
    legacy utilizzabile e bundle certificato utilizzabile. NON accorpa
    mai i casi in LEGACY_UNCERTIFIED.
    """
    if audit is None:
        return NO_USABLE_MODEL
    if (
        audit.conformita_d1 == CERTIFIED
        and audit.compatibilita_predict_live == COMPAT_SI
    ):
        return CERTIFIED
    if audit.compatibilita_predict_live == COMPAT_SI:
        return LEGACY_UNCERTIFIED
    if audit.compatibilita_predict_live == NON_VERIFICATA:
        return DEPLOYMENT_UNVERIFIED
    return NO_USABLE_MODEL


def build_report(
    model_dir: Path = MODEL_DIR,
    registry_dir: Path = MANIFEST_REGISTRY_DIR,
) -> dict:
    artifacts = [
        audit_artifact(p)
        for pattern in ("*.pkl", "*.pth")
        for p in sorted(model_dir.glob(pattern))
    ]
    sel = simulate_current_selection(model_dir)
    # il model.joblib del REGISTRY del selettore va censito come artefatto:
    # e' un candidato reale della selezione (non sta nei glob *.pkl/*.pth)
    if sel["via_registry"]:
        reg_audit = audit_artifact(Path(sel["via_registry"]))
        if not any(a.path == reg_audit.path for a in artifacts):
            artifacts.append(reg_audit)
    by_path = {a.path: a for a in artifacts}

    # stato della SELEZIONE e del DEPLOYMENT: dipende dal modello SELEZIONATO
    # e dalla sua compatibilita' col consumatore EFFETTIVO, non dalla semplice
    # esistenza di bundle conformi non selezionati
    selected_audit: ArtifactAudit | None = (
        by_path.get(sel["selezionato"]) if sel["selezionato"] else None
    )
    # regola CANONICA (unica implementazione: deployment_state_for)
    deployment_state = deployment_state_for(selected_audit)
    if selected_audit is None:
        selezione_stato = NO_USABLE_MODEL
    else:
        selezione_stato = selected_audit.conformita_d1

    return {
        "contratto": CONTRACT_VERSION,
        "generato_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "consumatore_effettivo": (
            "nightly_job.py -> select_model() -> predict_live.py (LEGACY); "
            "inferenza standard separata: predict_risk.py -> load_artifact()"
        ),
        "artefatti": [asdict(a) for a in artifacts],
        "registri_distinti": {
            "registry_del_selettore": (
                str(model_dir / SELECTOR_MODEL_TYPE / "current" / "model.joblib")
            ),
            "manifest_json": audit_manifest_registry(registry_dir),
            "mlflow_tracking": {
                "path": str(MLFLOW_DB),
                "ruolo": "tracking esperimenti: NESSUN job lo consulta",
                "esiste": MLFLOW_DB.exists(),
            },
        },
        "selezione_attuale_simulata": {
            **sel,
            "stato_artefatto_selezionato": (
                selected_audit.conformita_d1 if selected_audit else None
            ),
            "compatibilita_consumatore_effettivo": (
                selected_audit.compatibilita_predict_live
                if selected_audit else COMPAT_NO
            ),
            "compatibilita_inferenza_standard": (
                selected_audit.compatibilita_predict_risk if selected_audit else False
            ),
            "stato": selezione_stato,
        },
        "stato_deployment": deployment_state,
        "continuita_misurata": continuity_audit(),
    }


def _print_report(report: dict) -> None:
    print(f"Audit deployment ML — contratto {report['contratto']}")
    print(f"Consumatore effettivo: {report['consumatore_effettivo']}")
    print(f"Generato: {report['generato_utc']}")
    print()
    for a in report["artefatti"]:
        print(f"[{a['conformita_d1']}] {a['path']}")
        print(f"    {a['motivo_d1']}")
        print(
            f"    compat. predict_live (EFFETTIVO): "
            f"{a['compatibilita_predict_live']} | "
            f"compat. predict_risk (standard): "
            f"{a['compatibilita_predict_risk']} | "
            f"semantica: {a['compatibilita_semantica']}"
        )
        for d in a["dettagli"]:
            print(f"    · {d}")
    print()
    reg = report["registri_distinti"]
    print(f"Registry del selettore: {reg['registry_del_selettore']}")
    for m in reg["manifest_json"]:
        print(f"Manifest (NON operativo): {m.get('path')} — task={m.get('task')}")
        if not m.get("artifact_path_portabile", True):
            print(f"    · artifact_path NON portabile: {m.get('artifact_path')}")
    print(
        f"MLflow tracking: {reg['mlflow_tracking']['path']} "
        f"(esiste={reg['mlflow_tracking']['esiste']}, "
        "nessun job lo consulta)"
    )
    print()
    sel = report["selezione_attuale_simulata"]
    print("Selezione attuale (simulata, fedele a select_model):")
    print(f"  via registry xgboost/current: {sel['via_registry'] or '-'}")
    if sel["registry_errore"]:
        print(f"    errore registry: {sel['registry_errore']}")
    print(f"  via fallback mtime: {sel['via_fallback_mtime'] or '-'}")
    print(f"  selezionato oggi: {sel['selezionato'] or 'NESSUNO'}")
    print(f"  stato artefatto selezionato: {sel['stato_artefatto_selezionato']}")
    print(
        f"  compat. consumatore effettivo (predict_live): "
        f"{sel['compatibilita_consumatore_effettivo']}"
    )
    print(
        f"  compat. inferenza standard (predict_risk): "
        f"{sel['compatibilita_inferenza_standard']}"
    )
    print()
    cont = report["continuita_misurata"]
    print(f"Continuita' attuale: {cont['continuita_attuale']}")
    for p in cont["punti_di_uscita_con_errore"]:
        print(f"  · {p}")
    print()
    print(f"STATO DEPLOYMENT: {report['stato_deployment']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH", help="scrivi il report JSON su PATH")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--registry-dir", default=str(MANIFEST_REGISTRY_DIR))
    args = parser.parse_args(argv)
    report = build_report(Path(args.model_dir), Path(args.registry_dir))
    if args.json:
        Path(args.json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Report JSON scritto in: {args.json}")
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
