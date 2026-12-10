#!/usr/bin/env python3
"""Estrae la decorrelazione di coda (1 - CC_max) dalle cache CCF .npz
e integra le feature strutturali ed elastiche in seismic_output.duckdb.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def compute_band_decorrelation(
    npz_path: Path,
    coda_min: float,
    coda_max: float,
    baseline_days: int = 90,
    eps_max: float = 0.03,
    n_eps: int = 121,
    prefix: str = "deep",
) -> pd.DataFrame:
    with np.load(npz_path, allow_pickle=False) as z:
        days = np.asarray([str(d) for d in z["days"]])
        ccf = np.asarray(z["ccf"], dtype=np.float64)
        if "lags" in z.files:
            lags = np.asarray(z["lags"], dtype=np.float64)
        else:
            half_span = (ccf.shape[2] - 1) / (2.0 * 20.0)
            lags = np.linspace(-half_span, half_span, ccf.shape[2], dtype=np.float64)
        if "pairs" in z.files:
            raw_pairs = z["pairs"]
            pair_names = [
                f"{p[0]}_{p[1]}" if np.ndim(p) > 0 else str(p) for p in raw_pairs
            ]
        else:
            pair_names = [f"pair_{i}" for i in range(ccf.shape[1])]

    n_days, n_pairs, _ = ccf.shape
    coda_mask = (np.abs(lags) >= coda_min) & (np.abs(lags) <= coda_max)
    coda_lags = lags[coda_mask]
    eps_grid = np.linspace(-eps_max, eps_max, n_eps)

    cc_max_mat = np.full((n_days, n_pairs), np.nan, dtype=np.float64)
    decorr_mat = np.full((n_days, n_pairs), np.nan, dtype=np.float64)

    for p in range(n_pairs):
        ref_full = np.nanmean(ccf[:baseline_days, p, :], axis=0)
        if not np.isfinite(ref_full).all() or np.std(ref_full[coda_mask]) < 1e-12:
            continue

        ref_stretched = np.vstack([
            np.interp(coda_lags * (1.0 + eps), lags, ref_full, left=0.0, right=0.0)
            for eps in eps_grid
        ])
        ref_centered = ref_stretched - ref_stretched.mean(axis=1, keepdims=True)
        ref_norm = np.linalg.norm(ref_centered, axis=1, keepdims=True)
        ref_unit = np.divide(
            ref_centered, ref_norm, out=np.zeros_like(ref_centered), where=ref_norm > 1e-12
        )

        obs = ccf[:, p, :][:, coda_mask]
        valid = np.isfinite(obs).all(axis=1) & (np.std(obs, axis=1) > 1e-12)
        if not np.any(valid):
            continue

        obs_v = obs[valid]
        obs_centered = obs_v - obs_v.mean(axis=1, keepdims=True)
        obs_unit = obs_centered / np.linalg.norm(obs_centered, axis=1, keepdims=True)

        cc_grid = obs_unit @ ref_unit.T
        best_cc = np.clip(np.max(cc_grid, axis=1), -1.0, 1.0)
        cc_max_mat[valid, p] = best_cc
        decorr_mat[valid, p] = 1.0 - best_cc

    df = pd.DataFrame({"date": pd.to_datetime(days, format="%Y%m%d").date})
    df[f"cc_max_{prefix}_med"] = np.nanmedian(cc_max_mat, axis=1)
    df[f"decorr_{prefix}_med"] = np.nanmedian(decorr_mat, axis=1)
    df[f"decorr_{prefix}_iqr"] = (
        np.nanpercentile(decorr_mat, 75, axis=1) - np.nanpercentile(decorr_mat, 25, axis=1)
    )
    df[f"decorr_{prefix}_max"] = np.nanmax(decorr_mat, axis=1)

    base_slice = df[f"decorr_{prefix}_med"].iloc[:baseline_days]
    mu = float(np.nanmean(base_slice))
    sd = max(float(np.nanstd(base_slice, ddof=1)), 1e-6)
    df[f"decorr_{prefix}_zscore"] = (df[f"decorr_{prefix}_med"] - mu) / sd

    for p, pname in enumerate(pair_names):
        df[f"decorr_{prefix}_{pname}"] = decorr_mat[:, p]

    return df


def ingest_and_update_ml_view(db_path: Path, df_merged: pd.DataFrame) -> None:
    con = duckdb.connect(str(db_path))
    try:
        con.register("df_decorr_tmp", df_merged)
        con.execute("""
            CREATE OR REPLACE TABLE dvv_decorrelation_daily AS
            SELECT *, CURRENT_TIMESTAMP AS updated_at
            FROM df_decorr_tmp
            ORDER BY date
        """)
        con.unregister("df_decorr_tmp")

        has_surf = "decorr_surf_med" in df_merged.columns
        surf_exprs = (
            """
            COALESCE(d.decorr_surf_med, 0.0) AS decorr_surf_med,
            COALESCE(d.decorr_surf_zscore, 0.0) AS decorr_surf_zscore,
            COALESCE(d.decorr_diff_surf_deep, 0.0) AS decorr_diff_surf_deep
            """
            if has_surf
            else """
            0.0 AS decorr_surf_med,
            0.0 AS decorr_surf_zscore,
            0.0 AS decorr_diff_surf_deep
            """
        )

        con.execute(f"""
            CREATE OR REPLACE TABLE dvv_decorrelation_daily_complete AS
            WITH spine AS (
                SELECT CAST(gs AS DATE) AS date
                FROM generate_series(DATE '2020-01-01', DATE '2030-12-31', INTERVAL 1 DAY) AS t(gs)
            )
            SELECT
                s.date,
                COALESCE(d.cc_max_deep_med, 1.0) AS cc_max_deep_med,
                COALESCE(d.decorr_deep_med, 0.0) AS decorr_deep_med,
                COALESCE(d.decorr_deep_iqr, 0.0) AS decorr_deep_iqr,
                COALESCE(d.decorr_deep_max, 0.0) AS decorr_deep_max,
                COALESCE(d.decorr_deep_zscore, 0.0) AS decorr_deep_zscore,
                {surf_exprs}
            FROM spine s
            LEFT JOIN dvv_decorrelation_daily d ON d.date = s.date
            ORDER BY s.date
        """)

        tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        views = {r[0] for r in con.execute("SELECT view_name FROM duckdb_views()").fetchall()}
        if "ml_features_ready_view" not in views:
            print("⚠️ ml_features_ready_view non trovata: salvate solo le tabelle decorrelazione.")
            return

        dvv_cols: list[str] = []
        if "subsurface_dvv_daily" in tables:
            dvv_cols = [
                r[0]
                for r in con.execute("DESCRIBE subsurface_dvv_daily").fetchall()
                if r[0] not in ("date", "updated_at")
            ]

        decorr_cols = [
            "cc_max_deep_med",
            "decorr_deep_med",
            "decorr_deep_iqr",
            "decorr_deep_max",
            "decorr_deep_zscore",
            "decorr_surf_med",
            "decorr_surf_zscore",
            "decorr_diff_surf_deep",
        ]
        ext_set = set(dvv_cols + decorr_cols)

        cur_cols = [r[0] for r in con.execute("DESCRIBE ml_features_ready_view").fetchall()]
        has_any_ext = any(c in ext_set for c in cur_cols)

        # Materializza la vista base solo quando ml_features_ready_view è allo stato grezzo
        if "ml_features_base_mat" not in tables or not has_any_ext:
            con.execute("CREATE OR REPLACE TABLE ml_features_base_mat AS SELECT * FROM ml_features_ready_view;")

        dvv_select = ", ".join(f"s.{c}" for c in dvv_cols)
        dvv_join = (
            "LEFT JOIN subsurface_dvv_daily s ON s.date = CAST(b.timestamp AS DATE)"
            if dvv_cols
            else ""
        )
        select_parts = ["b.*"]
        if dvv_select:
            select_parts.append(dvv_select)
        select_parts.extend(f"d.{c}" for c in decorr_cols)

        con.execute(f"""
            CREATE OR REPLACE VIEW ml_features_ready_view AS
            SELECT
                {", ".join(select_parts)}
            FROM ml_features_base_mat b
            {dvv_join}
            LEFT JOIN dvv_decorrelation_daily_complete d
              ON d.date = CAST(b.timestamp AS DATE);
        """)

        final_cols = [r[0] for r in con.execute("DESCRIBE ml_features_ready_view").fetchall()]
        dvv_part = ""
        if "dv_v_med" in final_cols:
            dvv_val = con.execute("SELECT AVG(dv_v_med) FROM ml_features_ready_view").fetchone()[0]
            dvv_part = f" | dv_v_med={dvv_val:.4f}%"

        stats = con.execute("""
            SELECT COUNT(*), MIN(timestamp), MAX(timestamp), AVG(decorr_deep_med)
            FROM ml_features_ready_view
        """).fetchone()
        print(
            f"✅ ml_features_ready_view pronta ({len(final_cols)} colonne, {stats[0]} ore: "
            f"{stats[1]} -> {stats[2]}){dvv_part} | decorr_deep_med={stats[3]:.4f}"
        )
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep-npz", type=Path, default=Path("runs/real_ingv/ccf_cache/ccf_6pairs_0.5_2.0Hz.npz"))
    parser.add_argument("--surf-npz", type=Path, default=Path("runs/real_ingv/ccf_cache/ccf_6pairs_2.0_4.0Hz.npz"))
    parser.add_argument("--db-path", type=Path, default=Path("data/db/seismic_output.duckdb"))
    parser.add_argument("--baseline-days", type=int, default=90)
    parser.add_argument("--out-csv", type=Path, default=Path("runs/real_ingv/reports/dvv_decorrelation_daily.csv"))
    args = parser.parse_args()

    df_deep = compute_band_decorrelation(args.deep_npz, 8.0, 20.0, args.baseline_days, prefix="deep")
    if args.surf_npz.exists():
        df_surf = compute_band_decorrelation(args.surf_npz, 4.0, 14.0, args.baseline_days, prefix="surf")
        df_merged = pd.merge(df_deep, df_surf, on="date", how="outer").sort_values("date")
        df_merged["decorr_diff_surf_deep"] = df_merged["decorr_surf_med"] - df_merged["decorr_deep_med"]
    else:
        df_merged = df_deep

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_merged.to_csv(args.out_csv, index=False)
    ingest_and_update_ml_view(args.db_path, df_merged)


if __name__ == "__main__":
    main()
