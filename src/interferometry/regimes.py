"""Classificazione causale dei regimi strutturali di convergenza/divergenza
per l'interferometria del rumore sismico ambientale ai Campi Flegrei.

Vincolo critico (zero data leakage):
- Tutte le serie vengono prima reindicizzate su un calendario giornaliero
  continuo (freq='D') affinche' le finestre mobili rappresentino giorni solari
  reali e non posizioni d'array compresse.
- Ogni correlazione mobile (14g), z-score mobile (30g) e soglia di regime
  (mediana espansiva causale) al giorno t dipende esclusivamente da dati <= t.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

from src.interferometry.dvv import (
    BASELINE_DAYS,
    PAIRS,
    compute_network_dvv,
)

REGIME_LABELS: dict[int, str] = {
    0: "Warmup / Non classificato",
    1: "Convergenza Globale",
    2: "Divergenza Spaziale",
    3: "Divergenza Verticale",
    4: "Divergenza Doppia",
}

CONV_WINDOW_DAYS: int = 14
CONV_MIN_OBS: int = 7
DIV_Z_WINDOW_DAYS: int = 30
DIV_Z_MIN_OBS: int = 15
EXPANDING_MIN_PERIODS: int = 14


def _ensure_daily_calendar(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Normalizza la colonna data e reindicizza su calendario continuo senza buchi."""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col]).dt.normalize()
    out = out.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
    if out.empty:
        return out
    full_idx = pd.date_range(out[date_col].min(), out[date_col].max(), freq="D", name=date_col)
    return out.set_index(date_col).reindex(full_idx)


def compute_spatial_convergence(
    df_pairs_deep: pd.DataFrame,
    window_days: int = CONV_WINDOW_DAYS,
    min_obs: int = CONV_MIN_OBS,
) -> pd.DataFrame:
    """Calcola l'anisotropia spaziale (IQR) e la convergenza tra tratte (r medio 14g).

    Args:
        df_pairs_deep: DataFrame con colonne ['date', 'pair', 'dv_v'] (opzionale 'cc').
        window_days: Ampiezza finestra mobile causale in giorni solari.
        min_obs: Numero minimo di giorni validi nella finestra per stimare r.

    Returns:
        DataFrame indicizzato per date continue con colonne:
        ['spatial_iqr', 'spatial_conv_14d', 'n_active_pair_links']
    """
    df = df_pairs_deep.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    piv = df.pivot_table(index="date", columns="pair", values="dv_v", aggfunc="median").sort_index()
    if piv.empty:
        return pd.DataFrame(columns=["spatial_iqr", "spatial_conv_14d", "n_active_pair_links"])

    full_idx = pd.date_range(piv.index.min(), piv.index.max(), freq="D", name="date")
    piv = piv.reindex(full_idx)

    # IQR inter-tratta giornaliero (invariante azimutale)
    q75 = piv.quantile(0.75, axis=1)
    q25 = piv.quantile(0.25, axis=1)
    spatial_iqr = (q75 - q25).where(piv.notna().sum(axis=1) >= 2)

    # Correlazione mobile causale media tra tutte le coppie di tratte (15 combinazioni su 6 tratte)
    cols = list(piv.columns)
    pair_corrs: list[pd.Series] = []
    for c1, c2 in combinations(cols, 2):
        r_12 = piv[c1].rolling(window=window_days, min_periods=min_obs).corr(piv[c2])
        pair_corrs.append(r_12)

    if pair_corrs:
        corr_mat = pd.concat(pair_corrs, axis=1)
        n_links = corr_mat.notna().sum(axis=1).astype(int)
        spatial_conv = pd.Series(np.nan, index=full_idx, dtype=float)
        has_links = n_links > 0
        if has_links.any():
            spatial_conv.loc[has_links] = corr_mat.loc[has_links].mean(axis=1, skipna=True)
    else:
        spatial_conv = pd.Series(np.nan, index=full_idx)
        n_links = pd.Series(0, index=full_idx, dtype=int)

    return pd.DataFrame(
        {
            "spatial_iqr": spatial_iqr,
            "spatial_conv_14d": spatial_conv,
            "n_active_pair_links": n_links,
        },
        index=full_idx,
    )


def compute_vertical_coupling(
    df_net_deep: pd.DataFrame,
    df_net_surf: pd.DataFrame,
    conv_window_days: int = CONV_WINDOW_DAYS,
    conv_min_obs: int = CONV_MIN_OBS,
    div_window_days: int = DIV_Z_WINDOW_DAYS,
    div_min_obs: int = DIV_Z_MIN_OBS,
) -> pd.DataFrame:
    """Calcola la convergenza verticale (r 14g) e la divergenza z-score (30g)
    tra il serbatoio profondo (0.5-2.0 Hz) e la copertura superficiale (2.0-4.0 Hz).
    """
    deep = _ensure_daily_calendar(df_net_deep, "date")
    surf = _ensure_daily_calendar(df_net_surf, "date")

    start = min(deep.index.min(), surf.index.min())
    end = max(deep.index.max(), surf.index.max())
    full_idx = pd.date_range(start, end, freq="D", name="date")

    d_med = deep.reindex(full_idx)["dv_v_med"].astype(float)
    s_med = surf.reindex(full_idx)["dv_v_med"].astype(float)

    # 1. Coerenza di fase verticale su finestra causale di 14 giorni
    vert_conv_14d = d_med.rolling(window=conv_window_days, min_periods=conv_min_obs).corr(s_med)

    # 2. Divergenza verticale normalizzata causale su 30 giorni:
    #    z_30d(surf) - z_30d(deep) > 0 quando il serbatoio profondo subisce
    #    softening/pressurizzazione relativa rispetto allo strato superficiale.
    d_mu = d_med.rolling(window=div_window_days, min_periods=div_min_obs).mean()
    d_sd = d_med.rolling(window=div_window_days, min_periods=div_min_obs).std(ddof=0).clip(lower=1e-6)
    z_d_30 = (d_med - d_mu) / d_sd

    s_mu = s_med.rolling(window=div_window_days, min_periods=div_min_obs).mean()
    s_sd = s_med.rolling(window=div_window_days, min_periods=div_min_obs).std(ddof=0).clip(lower=1e-6)
    z_s_30 = (s_med - s_mu) / s_sd

    vert_div_z_30d = z_s_30 - z_d_30

    return pd.DataFrame(
        {
            "dv_v_med_deep": d_med,
            "dv_v_med_surf": s_med,
            "vert_conv_14d": vert_conv_14d,
            "vert_div_z_30d": vert_div_z_30d,
        },
        index=full_idx,
    )


def compute_rheological_index(
    df_net_deep: pd.DataFrame,
    df_decorr: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Indice reologico causale: z(decorr_deep) - |z(dv/v_deep)|.

    Valori <= 0 indicano regime poroelastico reversibile; valori > 0 segnalano
    dominanza del danno strutturale / riorganizzazione irreversibile degli scatterer.
    """
    deep = _ensure_daily_calendar(df_net_deep, "date")
    if df_decorr is None or "decorr_deep_zscore" not in df_decorr.columns:
        return pd.Series(np.nan, index=deep.index, name="rheol_div_index")

    dec = _ensure_daily_calendar(df_decorr, "date").reindex(deep.index)
    z_dec = dec["decorr_deep_zscore"].astype(float)
    z_dvv = deep["dv_v_zscore"].astype(float)
    rheol = z_dec - z_dvv.abs()
    rheol.name = "rheol_div_index"
    return rheol


def classify_structural_regimes(
    df_net_deep: pd.DataFrame,
    df_pairs_deep: pd.DataFrame,
    df_net_surf: pd.DataFrame,
    df_decorr: Optional[pd.DataFrame] = None,
    expanding_min_periods: int = EXPANDING_MIN_PERIODS,
) -> pd.DataFrame:
    """Classifica ogni giorno del calendario continuo nei 4 regimi strutturali
    usando esclusivamente soglie mediane espansive causali (zero data leakage).

    Regimi:
        1: Convergenza Globale   (spatial_conv >= med_causale & vert_conv >= med_causale)
        2: Divergenza Spaziale   (spatial_conv <  med_causale & vert_conv >= med_causale)
        3: Divergenza Verticale  (spatial_conv >= med_causale & vert_conv <  med_causale)
        4: Divergenza Doppia     (spatial_conv <  med_causale & vert_conv <  med_causale)
        0: Warmup / Non classificato
    """
    sp_df = compute_spatial_convergence(df_pairs_deep)
    vt_df = compute_vertical_coupling(df_net_deep, df_net_surf)
    rheol = compute_rheological_index(df_net_deep, df_decorr)

    full_idx = sp_df.index.union(vt_df.index).sort_values()
    out = pd.DataFrame(index=full_idx)
    out.index.name = "date"

    for col in sp_df.columns:
        out[col] = sp_df.reindex(full_idx)[col]
    for col in vt_df.columns:
        out[col] = vt_df.reindex(full_idx)[col]
    out["rheol_div_index"] = rheol.reindex(full_idx)

    # Soglie mediane espansive strettamente causali (usano solo osservazioni <= t)
    out["spatial_conv_thresh"] = (
        out["spatial_conv_14d"].expanding(min_periods=expanding_min_periods).median()
    )
    out["vert_conv_thresh"] = (
        out["vert_conv_14d"].expanding(min_periods=expanding_min_periods).median()
    )

    valid = (
        out["spatial_conv_14d"].notna()
        & out["vert_conv_14d"].notna()
        & out["spatial_conv_thresh"].notna()
        & out["vert_conv_thresh"].notna()
    )
    sp_div = out["spatial_conv_14d"] < out["spatial_conv_thresh"]
    vt_div = out["vert_conv_14d"] < out["vert_conv_thresh"]

    regime_id = np.zeros(len(out), dtype=int)
    regime_id[valid & (~sp_div) & (~vt_div)] = 1
    regime_id[valid & sp_div & (~vt_div)] = 2
    regime_id[valid & (~sp_div) & vt_div] = 3
    regime_id[valid & sp_div & vt_div] = 4

    out["regime_id"] = regime_id
    out["regime_label"] = out["regime_id"].map(REGIME_LABELS)
    out["is_vertical_divergent"] = valid & vt_div
    out["is_spatial_divergent"] = valid & sp_div
    out["is_double_divergent"] = valid & sp_div & vt_div

    return out.reset_index()


def evaluate_regime_synoptic_risk(
    regimes_df: pd.DataFrame,
    event_dates: pd.Series | pd.DatetimeIndex,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """Valuta la probabilita' prospettica a `horizon_days` giorni di almeno un
    evento target (es. M >= 3.5) condizionata al regime causale al giorno t.
    """
    df = regimes_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    ev_days = set(pd.DatetimeIndex(pd.to_datetime(event_dates)).normalize())
    has_event_next_h = np.zeros(len(df), dtype=bool)
    for i, d in enumerate(df["date"]):
        for h in range(1, horizon_days + 1):
            if (d + pd.Timedelta(days=h)) in ev_days:
                has_event_next_h[i] = True
                break
    df["target_next_h"] = has_event_next_h

    classified = df[df["regime_id"] > 0]
    base_rate = float(classified["target_next_h"].mean()) if len(classified) else np.nan

    rows = []
    for rid in (1, 2, 3, 4):
        sub = classified[classified["regime_id"] == rid]
        n = len(sub)
        prob = float(sub["target_next_h"].mean()) if n > 0 else np.nan
        lift = (prob / base_rate) if (n > 0 and base_rate and base_rate > 0) else np.nan
        rows.append(
            {
                "regime_id": rid,
                "regime_label": REGIME_LABELS[rid],
                "days": n,
                "prob_event_horizon": prob,
                "baseline_prob": base_rate,
                "lift": lift,
            }
        )
    return pd.DataFrame(rows)


def save_regimes_table(db_path: Path, regimes_df: pd.DataFrame) -> None:
    """Upsert idempotente della tabella `subsurface_regimes_daily` in DuckDB."""
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS subsurface_regimes_daily (
                date TIMESTAMP PRIMARY KEY,
                spatial_iqr DOUBLE,
                spatial_conv_14d DOUBLE,
                n_active_pair_links INTEGER,
                dv_v_med_deep DOUBLE,
                dv_v_med_surf DOUBLE,
                vert_conv_14d DOUBLE,
                vert_div_z_30d DOUBLE,
                rheol_div_index DOUBLE,
                spatial_conv_thresh DOUBLE,
                vert_conv_thresh DOUBLE,
                regime_id INTEGER,
                regime_label VARCHAR,
                is_vertical_divergent BOOLEAN,
                is_spatial_divergent BOOLEAN,
                is_double_divergent BOOLEAN
            );
            """
        )
        con.register("df_reg_tmp", regimes_df)
        con.execute(
            """
            INSERT INTO subsurface_regimes_daily (
                date, spatial_iqr, spatial_conv_14d, n_active_pair_links,
                dv_v_med_deep, dv_v_med_surf, vert_conv_14d, vert_div_z_30d,
                rheol_div_index, spatial_conv_thresh, vert_conv_thresh,
                regime_id, regime_label, is_vertical_divergent,
                is_spatial_divergent, is_double_divergent
            )
            SELECT
                date, spatial_iqr, spatial_conv_14d, n_active_pair_links,
                dv_v_med_deep, dv_v_med_surf, vert_conv_14d, vert_div_z_30d,
                rheol_div_index, spatial_conv_thresh, vert_conv_thresh,
                regime_id, regime_label, is_vertical_divergent,
                is_spatial_divergent, is_double_divergent
            FROM df_reg_tmp
            ON CONFLICT (date) DO UPDATE SET
                spatial_iqr = EXCLUDED.spatial_iqr,
                spatial_conv_14d = EXCLUDED.spatial_conv_14d,
                n_active_pair_links = EXCLUDED.n_active_pair_links,
                dv_v_med_deep = EXCLUDED.dv_v_med_deep,
                dv_v_med_surf = EXCLUDED.dv_v_med_surf,
                vert_conv_14d = EXCLUDED.vert_conv_14d,
                vert_div_z_30d = EXCLUDED.vert_div_z_30d,
                rheol_div_index = EXCLUDED.rheol_div_index,
                spatial_conv_thresh = EXCLUDED.spatial_conv_thresh,
                vert_conv_thresh = EXCLUDED.vert_conv_thresh,
                regime_id = EXCLUDED.regime_id,
                regime_label = EXCLUDED.regime_label,
                is_vertical_divergent = EXCLUDED.is_vertical_divergent,
                is_spatial_divergent = EXCLUDED.is_spatial_divergent,
                is_double_divergent = EXCLUDED.is_double_divergent;
            """
        )
        con.unregister("df_reg_tmp")
    finally:
        con.close()


def run_regimes_from_caches(
    db_path: Path,
    cache_deep_npz: Path,
    cache_surf_npz: Path,
    coda_min: float = 8.0,
    coda_max: float = 20.0,
    baseline_days: int = BASELINE_DAYS,
) -> pd.DataFrame:
    """Calcola i regimi strutturali dalle cache CCF deep/surf e aggiorna DuckDB."""
    with np.load(cache_deep_npz, allow_pickle=False) as zd:
        days_d = np.array([str(d) for d in zd["days"]])
        ccf_d = np.asarray(zd["ccf"], dtype=np.float32)
        pairs_d = [tuple(str(p).split("-")) for p in zd["pairs"]] if "pairs" in zd.files else list(PAIRS)
        half_span = (ccf_d.shape[2] - 1) / (2.0 * 20.0)
        lags_d = np.linspace(-half_span, half_span, ccf_d.shape[2])

    with np.load(cache_surf_npz, allow_pickle=False) as zs:
        days_s = np.array([str(d) for d in zs["days"]])
        ccf_s = np.asarray(zs["ccf"], dtype=np.float32)
        pairs_s = [tuple(str(p).split("-")) for p in zs["pairs"]] if "pairs" in zs.files else list(PAIRS)
        half_span_s = (ccf_s.shape[2] - 1) / (2.0 * 20.0)
        lags_s = np.linspace(-half_span_s, half_span_s, ccf_s.shape[2])

    if len(days_s) == 0:
        import logging
        logging.getLogger("regimes").warning(
            f"Cache banda superficiale vuota ({cache_surf_npz}): regimi non calcolati"
        )
        return pd.DataFrame()

    df_net_deep, df_pairs_deep = compute_network_dvv(
        days_d, ccf_d, pairs_d, lags_d, coda_min=coda_min, coda_max=coda_max, baseline_days=baseline_days
    )
    df_net_surf, _ = compute_network_dvv(
        days_s, ccf_s, pairs_s, lags_s, coda_min=4.0, coda_max=14.0, baseline_days=baseline_days
    )

    df_decorr: Optional[pd.DataFrame] = None
    if db_path.exists():
        con = duckdb.connect(str(db_path), read_only=True)
        tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        if "dvv_decorrelation_daily" in tables:
            df_decorr = con.execute("SELECT * FROM dvv_decorrelation_daily ORDER BY date").df()
        con.close()

    regimes_df = classify_structural_regimes(
        df_net_deep=df_net_deep,
        df_pairs_deep=df_pairs_deep,
        df_net_surf=df_net_surf,
        df_decorr=df_decorr,
    )
    save_regimes_table(db_path, regimes_df)
    return regimes_df
