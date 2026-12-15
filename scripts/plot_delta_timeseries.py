#!/usr/bin/env python3
"""Serie storica dei delta_seconds (variazione in delta s) per stazione.

Contorno all'analisi tomografica: plottizza l'andamento temporale di
delta_seconds aggregato (media giornaliera per stazione) con banda IQR,
più un pannello con la variazione day-over-day (Δ delta_seconds).

Dati: tabella raw_deltas del DuckDB (o CSV con --csv).

Uso:
    python scripts/plot_delta_timeseries.py --db-path data/db/seismic_output.duckdb \
        --out-dir runs/<run>/reports
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("plot_delta_timeseries")

DEFAULT_DB = PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb"


def load_from_db(db_path: Path) -> pd.DataFrame:
    import duckdb
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("""
        SELECT station_code, arrival_iso, delta_seconds
        FROM raw_deltas
        WHERE delta_seconds IS NOT NULL
        ORDER BY arrival_iso
    """).fetch_df()
    con.close()
    return df


def load_from_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    col_ts = "arrival_iso" if "arrival_iso" in df.columns else "start_iso"
    return df.rename(columns={"station": "station_code", col_ts: "arrival_iso"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Serie storica delta_seconds per stazione")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--csv", type=Path, default=None, help="CSV alternativo (es. station_deltas.csv)")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/reports"))
    parser.add_argument("--resample", default="D", help="Risoluzione aggregazione (H, D, W)")
    parser.add_argument("--min-stations", type=int, default=3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.csv:
        df = load_from_csv(args.csv)
    else:
        if not args.db_path.exists():
            logger.error(f"DB non trovato: {args.db_path}")
            sys.exit(1)
        df = load_from_db(args.db_path)

    if df.empty:
        logger.warning("Nessun dato delta_seconds disponibile.")
        return

    df["arrival_iso"] = pd.to_datetime(df["arrival_iso"])
    df = df.set_index("arrival_iso").sort_index()

    stations = df["station_code"].value_counts()
    stations = stations[stations >= args.min_stations].index.tolist()
    logger.info(f"Stazioni con >= {args.min_stations} misure: {len(stations)}")
    df = df[df["station_code"].isin(stations)]

    daily = df.groupby(["station_code", pd.Grouper(freq=args.resample)])["delta_seconds"].agg(
        ["mean", "median", lambda s: s.quantile(0.75) - s.quantile(0.25), "count"]
    ).reset_index()
    daily.columns = ["station", "time", "mean", "median", "iqr", "count"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2]})

    ax = axes[0]
    for st in stations:
        sub = daily[daily["station"] == st]
        ax.plot(sub["time"], sub["median"], lw=0.8, alpha=0.8, label=st)
        ax.fill_between(sub["time"], sub["median"] - sub["iqr"] / 2,
                        sub["median"] + sub["iqr"] / 2, alpha=0.15)
    ax.set_ylabel("delta_seconds (mediana + IQR)")
    ax.set_title(f"Serie storica delta_seconds — {len(stations)} stazioni (resample {args.resample})")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    pivot = daily.pivot(index="time", columns="station", values="median")
    delta_day = pivot.diff()
    for st in stations:
        if st in delta_day.columns:
            ax2.plot(delta_day.index, delta_day[st], lw=0.7, alpha=0.7, label=st)
    ax2.axhline(0, color="k", lw=0.5, ls="--")
    ax2.set_ylabel("Δ delta_seconds (day-over-day)")
    ax2.set_xlabel("data")
    ax2.set_title("Variazione giornaliera di delta_seconds")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_png = args.out_dir / "delta_seconds_timeseries.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    logger.info(f"✅ Grafico salvato: {out_png}")

    out_csv = args.out_dir / "delta_seconds_daily.csv"
    daily.to_csv(out_csv, index=False)
    logger.info(f"✅ Tabella salvata: {out_csv}")


if __name__ == "__main__":
    main()
