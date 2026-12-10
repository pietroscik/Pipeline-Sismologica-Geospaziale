#!/usr/bin/env python3
"""
Job notturno automatizzato della pipeline Campi Flegrei.

Catena: ingestione continua -> selezione modello -> predizione live -> allarmi.

Riparazioni (audit 2026-12-10, sez 8.5, P0):
- `continuous_ingestion.py` richiede `--stations-csv` (required=True):
  il job NON lo passava, quindi argparse falliva ogni notte con exit 2 e
  IL JOB NOTTURNO NON HA MAI COMPLETATO LA FASE 1.
- Il modello non e' piu' selezionato per mtime dai file grezzi di
  mobile/models: si usa il registry versionato (ModelVersionManager),
  con fallback esplicito e loggato.
- Il CSV dimostrativo `dataset_ml_sismico.csv` non puo' guidare allarmi
  reali: il job si rifiuta di default (opt-in --allow-demo-data).

NOTA PROVENIENZA: la predizione live usa lo stack legacy
(examples/mobile_devices). La migrazione al percorso canonico (bundle della
vista ML DuckDB, scripts/predict_risk.py) e' pianificata nella Fase D
dell'audit; questo commit rende onesto il legacy, non lo promuove a canonico.
"""

import argparse
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from utils import get_project_root, setup_logger

logger = setup_logger("nightly_job")
PROJECT_ROOT = get_project_root()

STATIONS_CSV_DEFAULT = PROJECT_ROOT / "examples" / "mobile_devices" / "stations.csv"
DEMO_DATA_CSV = PROJECT_ROOT / "examples" / "mobile_devices" / "dataset_ml_sismico.csv"


def run_command(cmd: list, error_msg: str) -> bool:
    logger.info(f"Esecuzione comando: {' '.join(str(c) for c in cmd[:4])} ...")
    try:
        subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"{error_msg}. Exit code: {e.returncode}")
        return False


def build_ingestion_cmd(
    python_exe: str, start_str: str, end_str: str,
    stations_csv: Path, window_days: int = 1,
) -> list:
    """Comando di ingestione CONTROLLATO: --stations-csv e' obbligatorio
    nel contratto CLI di continuous_ingestion.py (required=True)."""
    return [
        python_exe,
        str(PROJECT_ROOT / "scripts" / "continuous_ingestion.py"),
        "--start-date", start_str,
        "--end-date", end_str,
        "--window-days", str(window_days),
        "--stations-csv", str(stations_csv),
        "--auto-ingest",
    ]


def select_model() -> Path | None:
    """Modello dal REGISTRY VERSIONATO (non per mtime sui file grezzi).

    Precedenza: ModelVersionManager ('current' -> ultima versione);
    fallback: .pkl/.pth piu' recente in mobile/models con WARNING esplicito
    (selezione non versionata, incompatibile con la governance).
    """
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from mobile.model_versioning import get_model_manager

        manager = get_model_manager("xgboost")
        model, metadata = manager.load_model("current")
        if model is not None:
            version = metadata.get("version", "current")
            logger.info(f"Modello dal registry versionato: {version}")
            return metadata.get("model_path") or manager._get_version_dir("current") / "model.joblib"
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Registry non disponibile ({exc}): fallback per mtime")

    model_dir = PROJECT_ROOT / "mobile" / "models"
    if not model_dir.exists():
        logger.error(f"Cartella modelli non trovata: {model_dir}")
        return None
    models = list(model_dir.glob("*.pkl")) + list(model_dir.glob("*.pth"))
    if not models:
        logger.error("Nessun modello disponibile in mobile/models!")
        return None
    latest_model = max(models, key=lambda p: p.stat().st_mtime)
    logger.warning(
        f"ATTENZIONE: modello selezionato per mtime ({latest_model.name}), "
        "NON versionato: selezione non certificabile (audit sez 4.2)"
    )
    return latest_model


def validate_live_data(live_data_csv: Path, allow_demo: bool) -> bool:
    """Il CSV dimostrativo non puo' guidare allarmi reali senza opt-in."""
    if live_data_csv.resolve() == DEMO_DATA_CSV.resolve():
        if not allow_demo:
            logger.error(
                f"RIFIUTATO: {live_data_csv.name} e' un dataset DIMOSTRATIVO "
                "(examples/), non dati operativi. Un allarme generato su "
                "dati demo non e' difendibile. Usare dati dal percorso "
                "canonico (vista ML DuckDB) o passare --allow-demo-data "
                "solo per test."
            )
            return False
        logger.warning(
            "Predizione su dataset DIMOSTRATIVO (--allow-demo-data): "
            "il risultato NON ha validita' operativa"
        )
    if not live_data_csv.exists():
        logger.error(f"Dati non trovati: {live_data_csv}")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Job notturno automatizzato")
    parser.add_argument("--stations-csv", type=Path, default=STATIONS_CSV_DEFAULT)
    parser.add_argument("--allow-demo-data", action="store_true",
                        help="Consenti (solo per test) la predizione sul "
                             "CSV dimostrativo examples/")
    args = parser.parse_args()

    python_exe = sys.executable
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=1)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    logger.info("=" * 60)
    logger.info(f"AVVIO JOB NOTTURNO: {start_str} -> {end_str}")
    logger.info("=" * 60)

    # 1. INGESTIONE (contratto CLI rispettato: --stations-csv obbligatorio)
    logger.info("Fase 1: Download e ingestione nuovi dati FDSN...")
    ingestion_cmd = build_ingestion_cmd(
        python_exe, start_str, end_str, args.stations_csv
    )
    if not run_command(ingestion_cmd, "Errore durante l'ingestione continua"):
        logger.error("Job notturno interrotto nella fase di ingestione.")
        sys.exit(1)

    # 2. MODELLO (registry versionato, non mtime)
    logger.info("Fase 2: Selezione modello per l'inferenza...")
    model_path = select_model()
    if model_path is None or not Path(model_path).exists():
        logger.error(f"Modello non disponibile: {model_path}")
        sys.exit(1)

    # 3. PREDIZIONE (con guardia di provenienza dei dati)
    logger.info("Fase 3: Calcolo del rischio in tempo reale...")
    live_data_csv = DEMO_DATA_CSV  # legacy: da migrare al percorso DuckDB (Fase D)
    if not validate_live_data(live_data_csv, args.allow_demo_data):
        logger.error("Job notturno interrotto: dati non validi per la predizione.")
        sys.exit(1)

    predict_cmd = [
        python_exe,
        str(PROJECT_ROOT / "scripts" / "predict_live.py"),
        "--model", str(model_path),
        "--data", str(live_data_csv),
        "--threshold", "0.7",
    ]
    if not run_command(predict_cmd, "Errore durante la predizione live"):
        logger.error("Job notturno interrotto nella fase di predizione.")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("JOB NOTTURNO COMPLETATO CON SUCCESSO")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
