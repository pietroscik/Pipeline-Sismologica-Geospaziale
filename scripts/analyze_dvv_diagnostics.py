#!/usr/bin/env python3
"""Diagnostica geofisica del dv/v: multi-banda, tomografia, lead-lag.

Analisi (report tabellari + PNG in runs/real_ingv/reports/):
1. Confronto multi-banda 0.5-2.0 vs 2.0-4.0 Hz (regime profondo vs
   superficiale: perturbazioni idrogeologiche vs sorgenti idrotermali).
2. Tomografia qualitativa per raggio (Delta dv/v) tra due finestre
   temporali, mappa stazione-stazione (TwoSlopeNorm RdBu).
3. Confronto regimi sismici vs asismici (eventi localizzati nei Campi
   Flegrei: energia cumulata sum(10^1.5M) vs calo di dv_v_med).
4. Lead-lag prima di eventi M>=3.5: dv_v_zscore e dv_v_grad_5d nei 10
   giorni precedenti, escluso il periodo di baseline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("analyze_dvv")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb"
DEFAULT_REPORTS = PROJECT_ROOT / "runs" / "real_ingv" / "reports"

CF_LOCAL_BBOX = {"lat_min": 40.78, "lat_max": 40.88,
                 "lon_min": 14.05, "lon_max": 14.22}


def _load_net(csv_or_db, db_path: Path) -> pd.DataFrame:
    """Carica il dv/v giornaliero di rete da CSV o dalla tabella DuckDB."""
    if csv_or_db:
        df = pd.read_csv(csv_or_db, parse_dates=["date"])
    else:
        con = duckdb.connect(str(db_path), read_only=True)
        df = con.execute("SELECT * FROM subsurface_dvv_daily ORDER BY date").df()
        con.close()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def multi_band_comparison(df_deep, df_surf, out_dir: Path) -> float:
    """Correlazione r tra dv/v profondo (0.5-2 Hz) e superficiale (2-4 Hz).

    r alto: perturbazione coerente in profondita' e in superficie (es.
    variazione del carico idrogeologico). r basso con calo profondo:
    sorgente idrotermale/crostale localizzata in profondita'.
    """
    m = df_deep.merge(df_surf, on="date", suffixes=("_deep", "_surf"))
    m = m.dropna(subset=["dv_v_med_deep", "dv_v_med_surf"])
    r = float(m["dv_v_med_deep"].corr(m["dv_v_med_surf"])) if len(m) > 2 else np.nan

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(m["date"], m["dv_v_med_deep"], label="0.5-2.0 Hz (profondo)")
    ax.plot(m["date"], m["dv_v_med_surf"], label="2.0-4.0 Hz (superficiale)", alpha=0.8)
    ax.set_ylabel("dv/v (%)")
    ax.set_title(f"Confronto multi-banda (r = {r:.3f})" if np.isfinite(r)
                 else "Confronto multi-banda")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "dvv_multiband.png", dpi=150)
    plt.close(fig)

    logger.info(
        f"Multi-banda: r(deep, surf) = {r:.3f} su {len(m)} giorni comuni "
        "(r alto -> perturbazione idrogeologica; r basso con calo profondo "
        "-> sorgente idrotermale)"
    )
    return r


def pair_tomography(db_path: Path, base_end: str, target_start: str,
                    out_dir: Path) -> pd.DataFrame:
    """Delta dv/v per coppia tra finestra base e finestra target.

    Mappa qualitativa stazione-stazione: rosso = rallentamento,
    blu = accelerazione, centrata su zero (TwoSlopeNorm RdBu).
    """
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute(
        "SELECT pair, date, dv_v, cc FROM subsurface_dvv_pairs WHERE cc >= 0.5"
    ).df()
    con.close()
    if df.empty:
        logger.warning("subsurface_dvv_pairs vuota: tomografia saltata")
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    base = df[df["date"] <= pd.Timestamp(base_end)].groupby("pair")["dv_v"].median()
    target = df[df["date"] >= pd.Timestamp(target_start)].groupby("pair")["dv_v"].median()
    delta = (target - base).rename("delta_dvv").reset_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    if not delta.empty and delta["delta_dvv"].notna().any():
        vmax = float(np.nanmax(np.abs(delta["delta_dvv"]))) or 0.01
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        colors = plt.cm.RdBu(norm(delta["delta_dvv"].to_numpy()))
        ax.bar(delta["pair"], delta["delta_dvv"], color=colors)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("Delta dv/v (%)  [base -> target]")
        ax.set_title(f"Tomografia per raggio: base <= {base_end} vs target >= {target_start}")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "dvv_tomography_pairs.png", dpi=150)
    plt.close(fig)

    delta.to_csv(out_dir / "dvv_tomography_pairs.csv", index=False)
    logger.info(
        f"Tomografia per raggio: {len(delta)} coppie, range "
        f"[{delta['delta_dvv'].min():.4f}, {delta['delta_dvv'].max():.4f}] %"
    )
    return delta


def seismic_vs_aseismic(db_path: Path, df_net, out_dir: Path) -> pd.DataFrame:
    """Confronto tra fasi sismiche e asismiche locali vs calo di dv_v_med."""
    con = duckdb.connect(str(db_path), read_only=True)
    ev = con.execute(
        f"""
        SELECT time, magnitude, depth_km FROM catalog_events
        WHERE latitude BETWEEN {CF_LOCAL_BBOX['lat_min']} AND {CF_LOCAL_BBOX['lat_max']}
          AND longitude BETWEEN {CF_LOCAL_BBOX['lon_min']} AND {CF_LOCAL_BBOX['lon_max']}
        ORDER BY time
        """
    ).df()
    con.close()
    if ev.empty:
        logger.warning("catalog_events senza eventi locali: confronto saltato")
        return pd.DataFrame()

    ev["date"] = pd.to_datetime(ev["time"]).dt.normalize()
    daily = ev.groupby("date").agg(
        n_events=("magnitude", "size"),
        m_max=("magnitude", "max"),
        depth_median=("depth_km", "median"),
        energy_proxy=("magnitude", lambda x: float(np.sum(10 ** (1.5 * x)))),
    )
    seismic_days = set(daily.index)

    dv = df_net.set_index("date")
    on_seismic = dv.loc[dv.index.isin(seismic_days), "dv_v_med"]
    off_seismic = dv.loc[~dv.index.isin(seismic_days), "dv_v_med"]

    report = pd.DataFrame(
        {
            "fase": ["sismica (eventi localizzati)", "asismica"],
            "n_giorni": [len(on_seismic), len(off_seismic)],
            "dv_v_med_media": [
                float(np.nanmean(on_seismic)) if len(on_seismic) else np.nan,
                float(np.nanmean(off_seismic)) if len(off_seismic) else np.nan,
            ],
        }
    )
    daily.to_csv(out_dir / "dvv_seismic_daily_energy.csv")
    report.to_csv(out_dir / "dvv_seismic_vs_aseismic.csv", index=False)
    logger.info(
        f"Sismico vs asismico: {len(on_seismic)} giorni con eventi vs "
        f"{len(off_seismic)} senza; dv/v medio "
        f"{report.loc[0, 'dv_v_med_media']:.4f}% vs {report.loc[1, 'dv_v_med_media']:.4f}%"
    )
    return report


def lead_lag_analysis(db_path: Path, df_net, out_dir: Path,
                      min_magnitude: float = 3.5, lead_days: int = 10) -> pd.DataFrame:
    """Lead-lag: dv_v_zscore e dv_v_grad_5d nei giorni prima di eventi M>=3.5.

    Il periodo is_baseline e' escluso: durante la calibrazione lo z-score
    non e' ancora definitivo.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    ev = con.execute(
        f"""
        SELECT time, magnitude FROM catalog_events
        WHERE magnitude >= {min_magnitude}
          AND latitude BETWEEN {CF_LOCAL_BBOX['lat_min']} AND {CF_LOCAL_BBOX['lat_max']}
          AND longitude BETWEEN {CF_LOCAL_BBOX['lon_min']} AND {CF_LOCAL_BBOX['lon_max']}
        ORDER BY time
        """
    ).df()
    con.close()
    if ev.empty:
        logger.warning(f"Nessun evento locale M>={min_magnitude}: lead-lag saltato")
        return pd.DataFrame()

    net = df_net.set_index("date")
    rows = []
    for _, ev_row in ev.iterrows():
        t = pd.Timestamp(ev_row["time"])
        event_day = t.normalize()
        window = pd.date_range(event_day - pd.Timedelta(days=lead_days),
                               event_day - pd.Timedelta(days=1), freq="D")
        w = net.loc[net.index.isin(window) & ~net["is_baseline"].astype(bool)]
        rows.append(
            dict(
                event_time=t,
                magnitude=float(ev_row["magnitude"]),
                n_pre_days=len(w),
                zscore_min=float(w["dv_v_zscore"].min()) if len(w) else np.nan,
                zscore_median=float(w["dv_v_zscore"].median()) if len(w) else np.nan,
                grad_min=float(w["dv_v_grad_5d"].min()) if len(w) else np.nan,
                grad_median=float(w["dv_v_grad_5d"].median()) if len(w) else np.nan,
                dvv_min=float(w["dv_v_med"].min()) if len(w) else np.nan,
            )
        )
    df_lead = pd.DataFrame(rows)
    df_lead.to_csv(out_dir / "dvv_lead_lag_pre_events.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, title in (
        (axes[0], "zscore_median", "z-score dv/v (mediana)"),
        (axes[1], "grad_median", "gradiente 5 giorni (mediana)"),
    ):
        if len(df_lead):
            ax.bar(range(len(df_lead)), df_lead[col], color="C0")
            ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{title} — {lead_days}g pre evento M>={min_magnitude}")
        ax.set_xlabel("evento")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "dvv_lead_lag.png", dpi=150)
    plt.close(fig)

    logger.info(
        f"Lead-lag: {len(df_lead)} eventi M>={min_magnitude} analizzati "
        f"(z-score mediana pre-evento: "
        f"{df_lead['zscore_median'].median() if len(df_lead) else float('nan'):.3f})"
    )
    return df_lead


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnostica geofisica del dv/v (multi-banda, tomografia, lead-lag)"
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--deep-csv", type=str, default=None,
                        help="Report dv/v banda profonda 0.5-2.0 Hz")
    parser.add_argument("--surf-csv", type=str, default=None,
                        help="Report dv/v banda superficiale 2.0-4.0 Hz")
    parser.add_argument("--base-end", type=str, default=None,
                        help="Fine della finestra base della tomografia")
    parser.add_argument("--target-start", type=str, default=None,
                        help="Inizio della finestra target della tomografia")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORTS)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df_deep = _load_net(args.deep_csv, args.db_path)
    if df_deep.empty:
        logger.warning("Nessun dato dv/v profondo disponibile")
        return

    if args.surf_csv:
        df_surf = _load_net(args.surf_csv, args.db_path)
        if not df_surf.empty:
            multi_band_comparison(df_deep, df_surf, out_dir)

    if args.base_end and args.target_start:
        pair_tomography(args.db_path, args.base_end, args.target_start, out_dir)

    seismic_vs_aseismic(args.db_path, df_deep, out_dir)
    lead_lag_analysis(args.db_path, df_deep, out_dir)


if __name__ == "__main__":
    main()
