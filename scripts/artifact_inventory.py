#!/usr/bin/env python3
"""Censimento degli artefatti della pipeline (Fase B — diagnostico).

Implementa il contratto documentato in ``docs/ARTEFATTI_CONTRATTO.md``:
- ``ARTIFACTS``: registro dichiarativo produttore -> consumatore per ogni
  artefatto persistente (tracciato in Git o runtime).
- ``build_inventory()``: verifica sul filesystem, SENZA modificare alcun file,
  esistenza, dimensione, mtime (data di produzione) e stato osservato.

Uso:
    python scripts/artifact_inventory.py                 # report tabellare
    python scripts/artifact_inventory.py --json out.json  # report JSON
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CATEGORIES: tuple[str, ...] = (
    "input_acquisiti",
    "artefatti_intermedi",
    "artefatti_persistenti",
    "artefatti_operativi",
    "artefatti_geotodici",
    "artefatti_dimostrativi",
)

STATES: tuple[str, ...] = ("SUCCESS", "PARTIAL", "FAILED", "STALE", "MISSING")


@dataclass(frozen=True)
class Artifact:
    """Un record del contratto artefatti (docs/ARTEFATTI_CONTRATTO.md, sezione 2)."""

    id: str
    categoria: str
    percorso: str                       # pattern; '*' ammesso
    produttore: str
    consumatori: tuple[str, ...]
    chiave_temporale: str
    retention: str
    rigenerabile: bool
    data_validita: str                  # data dell'ultimo dato acquisito dichiarata
    tracciato_in_git: bool = False


ARTIFACTS: tuple[Artifact, ...] = (
    # ---- 5. Geotodici tracciati (data/derived, docs/figures) ----
    Artifact(
        id="T-01", categoria="artefatti_geotodici",
        percorso="data/derived/subsurface_dvv_daily_*.csv",
        produttore="scripts/run_dvv_pipeline.py",
        consumatori=("scripts/plot_divergence_regimes.py", "analisi SEA"),
        chiave_temporale="date (giornaliera, 2025-01-01..2026-11-26)",
        retention="snapshot congelato del cutoff", rigenerabile=True,
        data_validita="2026-11-26", tracciato_in_git=True,
    ),
    Artifact(
        id="T-02", categoria="artefatti_geotodici",
        percorso="data/derived/subsurface_dvv_pairs_*.csv",
        produttore="scripts/run_dvv_pipeline.py",
        consumatori=("scripts/plot_tomography_3d_drift.py",
                     "scripts/plot_tomography_3d_volumetric.py"),
        chiave_temporale="date, pair", retention="snapshot congelato",
        rigenerabile=True, data_validita="2026-11-26", tracciato_in_git=True,
    ),
    Artifact(
        id="T-03", categoria="artefatti_geotodici",
        percorso="data/derived/subsurface_regimes_daily_*.csv",
        produttore="src/interferometry/regimes.py (run_regimes_from_caches)",
        consumatori=("scripts/plot_divergence_regimes.py",
                     "evaluate_regime_synoptic_risk"),
        chiave_temporale="date", retention="snapshot congelato",
        rigenerabile=True, data_validita="2026-11-26", tracciato_in_git=True,
    ),
    Artifact(
        id="T-04", categoria="artefatti_geotodici",
        percorso="data/derived/sea_and_synoptic_risk_*.csv",
        produttore="analisi SEA / rischio prospettico",
        consumatori=("docs/INTERFEROMETRY_REGIMES_2025_2026.md",),
        chiave_temporale="date + finestre [-10d,-1d]",
        retention="snapshot di studio", rigenerabile=True,
        data_validita="2026-11-26", tracciato_in_git=True,
    ),
    Artifact(
        id="T-05", categoria="artefatti_geotodici",
        percorso="data/derived/dvv_decorrelation_daily_*.csv",
        produttore="scripts/extract_coda_decorrelation.py",
        consumatori=("report geotodici",),
        chiave_temporale="date", retention="snapshot di studio",
        rigenerabile=True, data_validita="2026-11-26", tracciato_in_git=True,
    ),
    Artifact(
        id="T-06", categoria="artefatti_geotodici",
        percorso="docs/figures/*.png",
        produttore="script di plotting (plot_*)",
        consumatori=("docs/INTERFEROMETRY_REGIMES_2025_2026.md",),
        chiave_temporale="cutoff 2026-11-26", retention="figure versionate",
        rigenerabile=True, data_validita="2026-11-26", tracciato_in_git=True,
    ),
    Artifact(
        id="T-07", categoria="artefatti_geotodici",
        percorso="runs/mappe_scoperte_automatiche/delta_*",
        produttore="pipeline mobile storica (run 30gg)",
        consumatori=(),  # consultazione GIS; nessun job schedulato
        chiave_temporale="run storico 30gg",
        retention="prodotto scientifico storico NON rigenerabile",
        rigenerabile=False, data_validita="run originario", tracciato_in_git=True,
    ),
    # ---- 3/4. Modelli e manifest tracciati ----
    Artifact(
        id="T-08", categoria="artefatti_persistenti",
        percorso="mobile/models/best_xgboost_modello_rischio_*.pkl",
        produttore="scripts/train_risk_model.py / mobile/train_risk_model.py",
        consumatori=("scripts/nightly_job.py (fallback per mtime)",
                     "scripts/predict_risk.py"),
        chiave_temporale="timestamp UTC nel nome file",
        retention="preservare fino a Fase D: cancellarli rompe il nightly job",
        rigenerabile=True, data_validita="timestamp di training",
        tracciato_in_git=True,
    ),
    Artifact(
        id="T-09", categoria="artefatti_operativi",
        percorso="mobile/models/{classifica_modelli.csv,modello_*_meta.json}",
        produttore="training / retraining",
        consumatori=("audit dei modelli",), chiave_temporale="timestamp nel nome",
        retention="conservare", rigenerabile=True,
        data_validita="timestamp di training", tracciato_in_git=True,
    ),
    Artifact(
        id="T-10", categoria="artefatti_operativi",
        percorso="models/registry/risk_model_*.json",
        produttore="mobile/model_versioning.py (ModelVersionManager)",
        consumatori=("scripts/nightly_job.py (select_model: registry -> fallback)",
                     "tests/mobile/test_model_versioning.py"),
        chiave_temporale="versione nel nome",
        retention="PRESERVARE OBBLIGATORIAMENTE (canale primario di selezione)",
        rigenerabile=True, data_validita="versione del modello",
        tracciato_in_git=True,
    ),
    # ---- 6. Dimostrativi ----
    Artifact(
        id="T-11", categoria="artefatti_dimostrativi",
        percorso="examples/mobile_devices/dataset_ml_sismico.csv",
        produttore="export storico",
        consumatori=("scripts/nightly_job.py (DEMO_DATA_CSV, guardia --allow-demo-data)",
                     "scripts/monthly_retrain_job.py"),
        chiave_temporale="snapshot storico",
        retention="demo: non eliminare prima della migrazione di monthly_retrain_job (Fase D)",
        rigenerabile=False, data_validita="snapshot storico", tracciato_in_git=True,
    ),
    Artifact(
        id="T-12", categoria="artefatti_dimostrativi",
        percorso="examples/mobile_devices/*.geojson",
        produttore="analisi mobile storica",
        consumatori=("pages/ (Streamlit)",),
        chiave_temporale="snapshot", retention="dimostrativi",
        rigenerabile=False, data_validita="snapshot", tracciato_in_git=True,
    ),
    Artifact(
        id="T-13", categoria="input_acquisiti",
        percorso="scripts/CampiFlegrei_StationXML.xml",
        produttore="export FDSN stazioni",
        consumatori=("riferimento di rete IV",),
        chiave_temporale="snapshot metadati stazioni",
        retention="rigenerabile da FDSN", rigenerabile=True,
        data_validita="data dell'export", tracciato_in_git=True,
    ),
    # ---- 1/3/4. Runtime fuori da Git ----
    Artifact(
        id="R-01", categoria="artefatti_persistenti",
        percorso="data/db/seismic_output.duckdb",
        produttore="ingest_runs_to_db.py, scripts/sync_ingv_catalog.py, run_dvv_pipeline.py",
        consumatori=("scripts/train_risk_model.py (ml_features_ready_view)",
                     "calcolo b-value (catalog_events)", "diagnostica dv/v"),
        chiave_temporale="archivio consolidato orario/giornaliero",
        retention="archivio canonico", rigenerabile=True,
        data_validita="catalog_max_ts / ultimo ingest",
    ),
    Artifact(
        id="R-04", categoria="input_acquisiti",
        percorso="runs/*/waveforms/*.mseed",
        produttore="run_pipeline.py / download FDSN",
        consumatori=("scripts/compute_mseed_deltas.py", "src/interferometry/dvv.py"),
        chiave_temporale="YYYYMMDDT000000 nel nome",
        retention="input del run; cleanup dopo ingest", rigenerabile=True,
        data_validita="finestra del download",
    ),
    Artifact(
        id="R-05", categoria="artefatti_intermedi",
        percorso="runs/*/interim/catalog_events.csv",
        produttore="run_pipeline.py (download del run)",
        consumatori=("fallback b-value (unico fallback ammesso)",),
        chiave_temporale="finestra del run", retention="vita del run",
        rigenerabile=True, data_validita="finestra del run",
    ),
    Artifact(
        id="R-07", categoria="artefatti_intermedi",
        percorso="runs/real_ingv/ccf_cache/ccf_6pairs_*.npz",
        produttore="src/interferometry/dvv.py (compute_or_update_ccf_cache)",
        consumatori=("compute_network_dvv", "run_regimes_from_caches",
                     "diagnostica dv/v"),
        chiave_temporale="days[] YYYYMMDD",
        retention="cache incrementale; MANIFEST PARAMETRI IN FASE C",
        rigenerabile=True, data_validita="ultimo giorno in cache",
    ),
    Artifact(
        id="R-08", categoria="artefatti_geotodici",
        percorso="runs/real_ingv/reports/*",
        produttore="run_dvv_pipeline.py, analyze_dvv_diagnostics.py",
        consumatori=("report geotodici",),
        chiave_temporale="date della serie",
        retention="report per run", rigenerabile=True,
        data_validita="ultimo giorno della cache CCF (NON la mtime)",
    ),
    Artifact(
        id="R-10", categoria="artefatti_operativi",
        percorso="mobile/alerts/alerts_log.{csv,jsonl}",
        produttore="mobile/alert_system.py (append-only)",
        consumatori=("audit allarmi", "dashboard"),
        chiave_temporale="timestamp allarme", retention="append-only",
        rigenerabile=False, data_validita="ultimo allarme",
    ),
    Artifact(
        id="R-11", categoria="artefatti_persistenti",
        percorso="mobile/models/*.pkl",
        produttore="monthly_retrain_job.py -> examples/mobile_devices/train_modello.py",
        consumatori=("scripts/nightly_job.py (fallback per mtime)",),
        chiave_temporale="timestamp nel nome",
        retention="il nightly job li legge: catena da preservare",
        rigenerabile=True, data_validita="timestamp di training",
    ),
    Artifact(
        id="R-12", categoria="artefatti_operativi",
        percorso="logs/*.log",
        produttore="logger della pipeline",
        consumatori=("diagnosi",),
        chiave_temporale="timestamp log", retention="rotazione manuale",
        rigenerabile=False, data_validita="ultima esecuzione",
    ),
    Artifact(
        id="R-13", categoria="artefatti_operativi",
        percorso="test_results/*.json",
        produttore="scripts/test_workflow.py",
        consumatori=(),  # nessun consumatore di runtime
        chiave_temporale="timestamp nel nome", retention="log di esecuzione",
        rigenerabile=True, data_validita="ultima esecuzione",
    ),
    Artifact(
        id="R-14", categoria="artefatti_operativi",
        percorso="mlflow.db",
        produttore="tracciamento esperimenti",
        consumatori=(),  # nessun job schedulato
        chiave_temporale="esperimento", retention="fuori da Git (.gitignore)",
        rigenerabile=False, data_validita="ultimo esperimento",
    ),
)


def validate_registry(artifacts: Sequence[Artifact]) -> None:
    """Solleva ValueError se il registro viola il contratto del documento."""
    seen: set[str] = set()
    for a in artifacts:
        if a.id in seen:
            raise ValueError(f"ID duplicato nel registro artefatti: {a.id}")
        seen.add(a.id)
        if a.categoria not in CATEGORIES:
            raise ValueError(
                f"{a.id}: categoria non ammessa '{a.categoria}'. "
                f"Ammesse: {CATEGORIES}"
            )
        if not a.produttore:
            raise ValueError(f"{a.id}: produttore mancante")
        if not a.chiave_temporale or not a.retention:
            raise ValueError(f"{a.id}: chiave temporale/retention mancanti")


@dataclass
class ObservedArtifact:
    id: str
    categoria: str
    percorso: str
    tracciato_in_git: bool
    stato: str            # SUCCESS / PARTIAL / MISSING
    n_files: int
    bytes_tot: int
    ultima_produzione: str  # mtime ISO dell'ultimo file o ""


def _expand_braces(pattern: str) -> list[str]:
    """Espande un singolo gruppo {a,b} in alternative esplicite."""
    start = pattern.find("{")
    if start == -1:
        return [pattern]
    end = pattern.find("}", start)
    if end == -1:
        return [pattern]
    alts = pattern[start + 1:end].split(",")
    return [pattern[:start] + a + pattern[end + 1:] for a in alts]


def _match(pattern: str) -> list[Path]:
    p = Path(pattern)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if "*" in str(p):
        return sorted(p.parent.glob(p.name))
    return [p] if p.exists() else []


def build_inventory(artifacts: Sequence[Artifact] = ARTIFACTS) -> list[ObservedArtifact]:
    """Censimento del filesystem: diagnostico, non modifica alcun file."""
    out: list[ObservedArtifact] = []
    for a in artifacts:
        matches: list[Path] = []
        for expanded in _expand_braces(a.percorso):
            matches.extend(m for m in _match(expanded) if m.is_file())
        if not matches:
            stato = "MISSING"
            n, tot, last = 0, 0, ""
        else:
            n = len(matches)
            tot = sum(m.stat().st_size for m in matches)
            last = max(matches, key=lambda m: m.stat().st_mtime)
            from datetime import datetime, timezone

            last = datetime.fromtimestamp(
                last.stat().st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds")
            stato = "SUCCESS" if "*" not in a.percorso else (
                "SUCCESS" if n >= 1 else "MISSING"
            )
        out.append(
            ObservedArtifact(
                id=a.id, categoria=a.categoria, percorso=a.percorso,
                tracciato_in_git=a.tracciato_in_git, stato=stato,
                n_files=n, bytes_tot=tot, ultima_produzione=last,
            )
        )
    return out


def _print_table(rows: Sequence[ObservedArtifact]) -> None:
    header = f"{'ID':<5} {'CATEGORIA':<24} {'STATO':<8} {'N':>3} {'KB':>9}  PERCORSO"
    print(header)
    print("-" * len(header))
    for r in rows:
        kb = r.bytes_tot / 1024.0
        print(
            f"{r.id:<5} {r.categoria:<24} {r.stato:<8} {r.n_files:>3} "
            f"{kb:>8.1f}K  {r.percorso}"
        )
    present = sum(1 for r in rows if r.stato != "MISSING")
    print(
        f"\n{present}/{len(rows)} artefatti presenti sul filesystem "
        f"(il resto è runtime assente su questo ambiente)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH", help="scrivi il report JSON su PATH")
    args = parser.parse_args(argv)

    validate_registry(ARTIFACTS)
    rows = build_inventory(ARTIFACTS)
    if args.json:
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Report JSON scritto in: {args.json}")
    else:
        _print_table(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
