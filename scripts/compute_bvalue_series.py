#!/usr/bin/env python3
"""Produzione SPERIMENTALE della serie b-value rolling (Fase D3-A).

Legge il catalogo certificato (catalog_events dal DuckDB, con il bbox
canonico riusato da calculate_b_value.py), calcola la serie oraria del
b-value rolling con finestra [t-24h, t) e la scrive su CSV.

ARTEFATTO SPERIMENTALE: la feature resta RISERVATA nel contratto D1.
NESSUNA modifica a vista ML, predict_live, bundle, selettore o baseline.

Uso:
    python scripts/compute_bvalue_series.py \
        --db-path data/db/seismic_output.duckdb \
        --output reports/bvalue_series_experiment.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "examples" / "mobile_devices"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bvalue_series import (  # noqa: E402
    BvalueSeriesConfig,
    compute_bvalue_rolling,
    series_coverage_report,
)
from calculate_b_value import load_catalog  # noqa: E402  (bbox canonico)


def build_hourly_grid(catalog: pd.DataFrame, end: str | None) -> pd.DatetimeIndex:
    """Griglia oraria TZ-AWARE UTC: da mezzanotte del primo evento a 'end'.

    Il catalogo e' naive-UTC (convenzione TIMESTAMP DuckDB): la griglia
    viene localizzata UTC per soddisfare la validazione del modulo."""
    start = pd.to_datetime(catalog["time"].min()).floor("h").tz_localize("UTC")
    if end is not None:
        # --end e' un GIORNO: incluso per intero (fino alle 23:00)
        last = (
            pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
        ).tz_localize("UTC")
    else:
        last = pd.to_datetime(catalog["time"].max()).ceil("h").tz_localize("UTC")
    return pd.date_range(start=start, end=last, freq="h")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path", type=Path,
        default=PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="CSV sperimentale della serie (artefatto D3-A, NON in Git)",
    )
    parser.add_argument(
        "--end", type=str, default=None,
        help="Data finale INCLUSIVA (YYYY-MM-DD): la griglia copre "
             "l'intera giornata, fino alle 23:00",
    )
    parser.add_argument("--window-hours", type=int, default=24)
    args = parser.parse_args(argv)

    catalog, provenienza = load_catalog(
        args.db_path, None, "magnitude"
    )
    if catalog.empty:
        print("Catalogo vuoto: nessuna serie prodotta.")
        return 1
    grid = build_hourly_grid(catalog, args.end)
    config = BvalueSeriesConfig(window_hours=args.window_hours)
    series = compute_bvalue_rolling(catalog, grid, config)
    report = series_coverage_report(series)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(args.output, index=False)
    meta_path = args.output.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({
        "provenienza": provenienza,
        "config": config.__dict__,
        "copertura": report,
        "nota": "serie SPERIMENTALE D3-A: feature riservata, nessun uso ML",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Serie scritta in: {args.output}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
