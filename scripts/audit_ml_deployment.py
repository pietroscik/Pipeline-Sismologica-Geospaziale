#!/usr/bin/env python3
"""Audit D2 della deployment ML (SOLETTAMENTE READ-ONLY, nessun cambiamento
comportamentale).

Censisce gli artefatti modello utilizzabili dall'inferenza, li classifica
contro il contratto D1 (src/ml_contract.py) e SIMULA la selezione attuale
(nightly_job.select_model: registry -> fallback mtime) senza eseguire il
monitor né modificare alcun artefatto.

Stati operativi espliciti (D2):
- CERTIFIED            bundle conforme al contratto D1, utilizzabile;
- LEGACY_UNCERTIFIED   artefatto esistente ma non conforme (Booster grezzo,
                       bundle senza contract_version, regressore legacy):
                       gestito secondo policy transitoria ESPLICITA, mai
                       silenziosamente;
- NO_USABLE_MODEL      nessun modello utilizzabile: il monitoraggio resta
                       attivo e i report continuano SENZA previsione ML.

Uso:
    python scripts/audit_ml_deployment.py               # report tabellare
    python scripts/audit_ml_deployment.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_contract import (  # noqa: E402
    CONTRACT_VERSION,
    validate_bundle,
)

MODEL_DIR = PROJECT_ROOT / "mobile" / "models"
REGISTRY_DIR = PROJECT_ROOT / "models" / "registry"

CERTIFIED = "CERTIFIED"
LEGACY_UNCERTIFIED = "LEGACY_UNCERTIFIED"
NO_USABLE_MODEL = "NO_USABLE_MODEL"


@dataclass
class ArtifactAudit:
    path: str
    formato: str                # "bundle_dict" / "raw_booster" / "joblib_oggetto" / ...
    stato: str                  # CERTIFIED / LEGACY_UNCERTIFIED
    motivo: str
    errori_contratto: list[str] = field(default_factory=list)
    mtime: str = ""
    consumatori_attuali: tuple[str, ...] = ()


def _load_quietly(path: Path):
    import joblib

    try:
        return joblib.load(path), None
    except Exception as exc:  # noqa: BLE001
        return None, f"caricamento fallito: {exc}"


def audit_artifact(path: Path) -> ArtifactAudit:
    """Classifica UN artefatto modello contro il contratto D1 (read-only)."""
    obj, err = _load_quietly(path)
    mtime = datetime.fromtimestamp(
        path.stat().st_mtime, tz=timezone.utc
    ).isoformat(timespec="seconds")
    consumatori = (
        "scripts/nightly_job.py (fallback mtime)",
        "scripts/predict_risk.py (load_artifact)",
    )
    if err is not None:
        return ArtifactAudit(
            path=str(path), formato="illeggibile", stato=LEGACY_UNCERTIFIED,
            motivo=err, mtime=mtime, consumatori_attuali=consumatori,
        )
    if not isinstance(obj, dict):
        tipo = type(obj).__name__
        return ArtifactAudit(
            path=str(path), formato=f"raw_{tipo}", stato=LEGACY_UNCERTIFIED,
            motivo=(
                f"oggetto {tipo} non bundle dict: pre-data PR #49 "
                "(modello serializzato senza scaler/feature_names/threshold/"
                "contract_version); load_artifact di predict_risk.py lo "
                "RIFIUTEREbbe a runtime"
            ),
            mtime=mtime, consumatori_attuali=consumatori,
        )
    rep = validate_bundle(obj)
    formato = "bundle_dict"
    if rep.ok:
        return ArtifactAudit(
            path=str(path), formato=formato, stato=CERTIFIED,
            motivo=f"conforme al contratto {CONTRACT_VERSION}",
            errori_contratto=[f"W: {w}" for w in rep.warnings],
            mtime=mtime, consumatori_attuali=consumatori,
        )
    return ArtifactAudit(
        path=str(path), formato=formato, stato=LEGACY_UNCERTIFIED,
        motivo="bundle dict NON conforme al contratto D1",
        errori_contratto=rep.errors, mtime=mtime,
        consumatori_attuali=consumatori,
    )


def audit_registry() -> list[dict]:
    """Censisce i JSON del registry (percorso, portabilita', coerenza)."""
    out: list[dict] = []
    for p in sorted(REGISTRY_DIR.glob("*.json")):
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            out.append({"path": str(p), "errore": str(exc)})
            continue
        artifact = meta.get("artifact_path", "")
        portabile = not (":\\" in artifact or artifact.startswith("/"))
        out.append({
            "path": str(p),
            "version": meta.get("version"),
            "model_type": (meta.get("params") or {}).get("model_type"),
            "metrics_keys": sorted((meta.get("metrics") or {}).keys()),
            "task": (
                "regressore (mse/rmse) — stack retraining legacy, NON il "
                "classificatore di rischio"
                if "mse" in (meta.get("metrics") or {})
                else "sconosciuto"
            ),
            "artifact_path": artifact,
            "artifact_path_portabile": portabile,
            "dataset": (meta.get("params") or {}).get("dataset") or "",
        })
    return out


def simulate_current_selection(model_dir: Path = MODEL_DIR) -> dict:
    """Simula (senza eseguire il monitor) la selezione DI OGGI.

    Replica l'ordine di nightly_job.select_model: registry versionato ->
    fallback .pkl/.pth per mtime. Riporta cosa verrebbe selezionato ora e
    se l'inferenza standard riuscirebbe su quel file.
    """
    sel: dict = {
        "via_registry": None, "registry_errore": "", "via_fallback_mtime": None,
        "selezionato": None, "inferenza_standard riuscirebbe": False,
    }
    # 1) registry: il manager richiede <version_dir>/model.joblib
    current_dir = model_dir / "random_forest" / "current"
    joblib_path = current_dir / "model.joblib"
    if joblib_path.exists():
        sel["via_registry"] = str(joblib_path)
        sel["selezionato"] = str(joblib_path)
    else:
        sel["registry_errore"] = (
            f"registry non utilizzabile: manca {joblib_path} "
            "(metadata.json presente, model.joblib assente)"
        )
    # 2) fallback mtime (stessa logica di select_model)
    if sel["selezionato"] is None:
        candidates = sorted(model_dir.glob("*.pkl")) + sorted(model_dir.glob("*.pth"))
        if candidates:
            latest = max(candidates, key=lambda p: p.stat().st_mtime)
            sel["via_fallback_mtime"] = str(latest)
            sel["selezionato"] = str(latest)
        else:
            sel["registry_errore"] += "; nessun .pkl/.pth in mobile/models"
    # l'inferenza standard (predict_risk.load_artifact) richiede un bundle dict
    if sel["selezionato"]:
        obj, err = _load_quietly(Path(sel["selezionato"]))
        sel["inferenza_standard riuscirebbe"] = (
            err is None and isinstance(obj, dict)
        )
    return sel


def build_report(model_dir: Path = MODEL_DIR) -> dict:
    artifacts: list[ArtifactAudit] = []
    for pattern in ("*.pkl", "*.pth"):
        for p in sorted(model_dir.glob(pattern)):
            artifacts.append(audit_artifact(p))
    certified = [a for a in artifacts if a.stato == CERTIFIED]
    deployment_state = CERTIFIED if certified else (
        LEGACY_UNCERTIFIED if artifacts else NO_USABLE_MODEL
    )
    return {
        "contratto": CONTRACT_VERSION,
        "generato_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artefatti": [asdict(a) for a in artifacts],
        "registry": audit_registry(),
        "selezione_attuale_simulata": simulate_current_selection(model_dir),
        "stato_deployment": deployment_state,
        "nota_continuita": (
            "NO_USABLE_MODEL/LEGACY_UNCERTIFIED non interrompono il "
            "monitoraggio: i job e i report geotodici continuano senza "
            "previsione ML certificata (stato esplicito, non eccezione)"
        ),
    }


def _print_report(report: dict) -> None:
    print(f"Audit deployment ML — contratto {report['contratto']}")
    print(f"Generato: {report['generato_utc']}")
    print()
    for a in report["artefatti"]:
        print(f"[{a['stato']}] {a['path']}")
        print(f"    formato: {a['formato']} — {a['motivo']}")
        for e in a["errori_contratto"]:
            print(f"    · {e}")
    print()
    print("Registry versionato:")
    for r in report["registry"]:
        print(
            f"  {r.get('path')} — version={r.get('version')} "
            f"type={r.get('model_type')} task={r.get('task')}"
        )
        if not r.get("artifact_path_portabile", True):
            print(f"    · artifact_path NON portabile: {r.get('artifact_path')}")
    print()
    sel = report["selezione_attuale_simulata"]
    print("Selezione attuale (simulata, nightly_job.select_model):")
    print(f"  via registry: {sel['via_registry'] or '-'} {sel['registry_errore']}")
    print(f"  via fallback mtime: {sel['via_fallback_mtime'] or '-'}")
    print(f"  selezionato oggi: {sel['selezionato'] or 'NESSUNO'}")
    print(f"  inferenza standard riuscirebbe: {sel['inferenza_standard riuscirebbe']}")
    print()
    print(f"STATO DEPLOYMENT: {report['stato_deployment']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH", help="scrivi il report JSON su PATH")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    args = parser.parse_args(argv)
    report = build_report(Path(args.model_dir))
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
