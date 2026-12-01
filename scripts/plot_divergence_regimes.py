#!/usr/bin/env python3
"""Diagnostica grafica e statistica dei regimi di convergenza e divergenza
(spaziale, verticale, reologica) ai Campi Flegrei con gestione esplicita dei gap.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


REGIME_COLORS = {
    1: ("#2b8cbe", "1. Convergenza Globale (Forzante esterno)"),
    2: ("#feb24c", "2. Divergenza Spaziale (Localizzazione stress)"),
    3: ("#fc4e2a", "3. Divergenza Verticale (Pressurizz. profonda)"),
    4: ("#b10026", "4. Divergenza Doppia (Crisi strutturale)"),
}


def roll_z(s: pd.Series, w: int = 30, min_periods: int = 7) -> pd.Series:
    mean = s.rolling(w, min_periods=min_periods).mean()
    std = s.rolling(w, min_periods=min_periods).std().clip(lower=1e-5)
    return (s - mean) / std


def load_regime_series(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(db_path), read_only=True)

    # 1. Tratte elastiche giornaliere (subsurface_dvv_pairs)
    p_info = con.execute("DESCRIBE subsurface_dvv_pairs").fetchall()
    p_cols = [r[0] for r in p_info]
    val_col = "dv_v" if "dv_v" in p_cols else next(c for c in p_cols if "dv" in c.lower())
    if "pair" in p_cols:
        pairs = con.execute(
            f"SELECT CAST(date AS DATE) AS date, pair, {val_col} AS dv_v FROM subsurface_dvv_pairs"
        ).df()
    else:
        str_cols = [r[0] for r in p_info if "VARCHAR" in r[1].upper() and r[0].lower() != "date"]
        pairs = con.execute(
            f"SELECT CAST(date AS DATE) AS date, ({str_cols[0]} || '_' || {str_cols[1]}) AS pair, {val_col} AS dv_v "
            "FROM subsurface_dvv_pairs"
        ).df()
    pairs["date"] = pd.to_datetime(pairs["date"]).dt.normalize()

    # 2. Decorrelazione multi-banda e per-tratta (dvv_decorrelation_daily)
    dec = con.execute("SELECT * FROM dvv_decorrelation_daily ORDER BY date").df()
    dec["date"] = pd.to_datetime(dec["date"]).dt.normalize()

    # 3. Eventi M >= 3.5 da catalog_events
    c_info = con.execute("DESCRIBE catalog_events").fetchall()
    num_types = ("DOUBLE", "FLOAT", "DECIMAL", "REAL", "INT")
    t_col = next(r[0] for r in c_info if any(k in r[0].lower() for k in ("time", "orig", "timestamp", "date")))
    m_col = next(
        r[0] for r in c_info
        if any(dt in r[1].upper() for dt in num_types)
        and any(k in r[0].lower() for k in ("mag", "ml", "md"))
        and "type" not in r[0].lower()
    )
    ev_df = con.execute(
        f"SELECT DISTINCT CAST({t_col} AS DATE) AS ev_date, MAX({m_col}) AS max_mag "
        f"FROM catalog_events WHERE {m_col} >= 3.5 GROUP BY 1 ORDER BY 1"
    ).df()
    ev_df["ev_date"] = pd.to_datetime(ev_df["ev_date"]).dt.normalize()
    con.close()

    # Reindicizzazione su calendario continuo giornaliero (previene bridging sui gap)
    piv_raw = pairs.pivot_table(index="date", columns="pair", values="dv_v", aggfunc="median").sort_index()
    full_idx = pd.date_range(piv_raw.index.min(), piv_raw.index.max(), freq="D", name="date")

    piv = piv_raw.reindex(full_idx)
    dec_idx = dec.set_index("date").reindex(full_idx)
    observed_mask = piv.notna().any(axis=1) & dec_idx["decorr_deep_med"].notna()

    pair_names = list(piv.columns)
    spatial_iqr = piv.quantile(0.75, axis=1) - piv.quantile(0.25, axis=1)
    pair_corrs = [
        piv[pair_names[i]].rolling(14, min_periods=7).corr(piv[pair_names[j]])
        for i in range(len(pair_names))
        for j in range(i + 1, len(pair_names))
    ]
    spatial_conv_14d = pd.concat(pair_corrs, axis=1).mean(axis=1)

    dec_pair_cols = [
        c for c in dec_idx.columns
        if c.startswith("decorr_deep_")
        and c not in {"decorr_deep_med", "decorr_deep_iqr", "decorr_deep_max", "decorr_deep_zscore"}
    ]
    decorr_spatial_iqr = (
        (dec_idx[dec_pair_cols].quantile(0.75, axis=1) - dec_idx[dec_pair_cols].quantile(0.25, axis=1))
        if dec_pair_cols
        else dec_idx["decorr_deep_iqr"]
    )

    dvv_med = piv.median(axis=1)
    vert_conv_14d = dec_idx["decorr_deep_med"].rolling(14, min_periods=7).corr(dec_idx["decorr_surf_med"])
    z_dec_deep = roll_z(dec_idx["decorr_deep_med"], w=30, min_periods=7)
    z_dec_surf = roll_z(dec_idx["decorr_surf_med"], w=30, min_periods=7)
    vert_div_z = z_dec_deep - z_dec_surf

    z_dvv = roll_z(dvv_med, w=30, min_periods=7)
    rheol_div_index = z_dec_deep - z_dvv.abs()

    df = pd.DataFrame({
        "date": full_idx,
        "is_observed": observed_mask.to_numpy(),
        "dvv_med": dvv_med.to_numpy(),
        "spatial_iqr": spatial_iqr.to_numpy(),
        "decorr_spatial_iqr": decorr_spatial_iqr.to_numpy(),
        "spatial_conv_14d": spatial_conv_14d.to_numpy(),
        "vert_conv_14d": vert_conv_14d.to_numpy(),
        "vert_div_z": vert_div_z.to_numpy(),
        "rheol_div_index": rheol_div_index.to_numpy(),
    })

    # Maschera esplicitamente i giorni non osservati come NaN
    metric_cols = [
        "dvv_med", "spatial_iqr", "decorr_spatial_iqr",
        "spatial_conv_14d", "vert_conv_14d", "vert_div_z", "rheol_div_index",
    ]
    df.loc[~df["is_observed"], metric_cols] = np.nan

    # Soglie mediane espansive 100% causali (ignorano i NaN dei gap senza propagarli)
    df["sp_med_causal"] = df["spatial_conv_14d"].expanding(min_periods=20).median()
    df["vt_med_causal"] = df["vert_conv_14d"].expanding(min_periods=20).median()
    df.loc[~df["is_observed"], ["sp_med_causal", "vt_med_causal"]] = np.nan

    valid_state = (
        df["is_observed"]
        & df["spatial_conv_14d"].notna()
        & df["vert_conv_14d"].notna()
        & df["sp_med_causal"].notna()
        & df["vt_med_causal"].notna()
    )
    sp_div = df["spatial_conv_14d"] < df["sp_med_causal"]
    vt_div = df["vert_conv_14d"] < df["vt_med_causal"]
    df["regime_id"] = np.where(
        ~valid_state,
        0,
        np.select([(~sp_div) & (~vt_div), sp_div & (~vt_div), (~sp_div) & vt_div, sp_div & vt_div], [1, 2, 3, 4], default=0),
    )

    # Filtra eventi nella finestra e applica declustering a 7 giorni
    d_min, d_max = df["date"].min(), df["date"].max()
    ev_df = ev_df[(ev_df["ev_date"] >= d_min) & (ev_df["ev_date"] <= d_max)].sort_values("ev_date").reset_index(drop=True)

    declustered = []
    last_dt = pd.Timestamp("1900-01-01")
    for _, row in ev_df.iterrows():
        if (row["ev_date"] - last_dt).days >= 7:
            declustered.append(row)
            last_dt = row["ev_date"]
        elif row["max_mag"] > declustered[-1]["max_mag"]:
            declustered[-1] = row
    ev_decl = pd.DataFrame(declustered)

    ev_set = set(ev_df["ev_date"])
    df["target_m35_next7d"] = [
        int(any((d + pd.Timedelta(days=k)) in ev_set for k in range(1, 8)))
        for d in df["date"]
    ]
    return df, ev_df, ev_decl


def print_gap_cleaned_diagnostics(df: pd.DataFrame, ev_decl: pd.DataFrame) -> None:
    n_cal = len(df)
    n_obs = int(df["is_observed"].sum())
    print(f"Calendario continuo: {df['date'].min().date()} -> {df['date'].max().date()} ({n_cal}g totali | {n_obs}g osservati | {n_cal - n_obs}g gap)\n")

    pre10_mask = np.zeros(len(df), dtype=bool)
    pre5_mask = np.zeros(len(df), dtype=bool)
    excl_mask = np.zeros(len(df), dtype=bool)

    for ed in ev_decl["ev_date"]:
        diff_d = (df["date"] - ed).dt.days
        pre10_mask |= (diff_d >= -10) & (diff_d <= -1)
        pre5_mask |= (diff_d >= -5) & (diff_d <= -1)
        excl_mask |= (diff_d >= -15) & (diff_d <= 10)

    bg_mask = (~excl_mask) & df["is_observed"].to_numpy()
    pre10_mask &= df["is_observed"].to_numpy()
    pre5_mask &= df["is_observed"].to_numpy()

    metrics = [
        ("spatial_iqr", "Spaziale Elastico: IQR tra tratte (%)"),
        ("spatial_conv_14d", "Spaziale Elastico: Convergenza 14d (r)"),
        ("decorr_spatial_iqr", "Spaziale Strutturale: IQR decorr tratte"),
        ("vert_conv_14d", "Verticale: Convergenza Deep-Surf (r 14d)"),
        ("vert_div_z", "Verticale: Divergenza Deep - Surf (z)"),
        ("rheol_div_index", "Reologico: Indice Danno - |Elastico| (z)"),
    ]

    sea_rows = []
    for col, label in metrics:
        bg_vals = df.loc[bg_mask, col].dropna().to_numpy()
        p10_vals = df.loc[pre10_mask, col].dropna().to_numpy()
        p5_vals = df.loc[pre5_mask, col].dropna().to_numpy()
        u_stat, p_val = mannwhitneyu(p10_vals, bg_vals, alternative="two-sided")
        cliffs_d = (2.0 * u_stat / (len(p10_vals) * len(bg_vals))) - 1.0
        sea_rows.append({
            "Indicatore": label,
            "Background": float(np.median(bg_vals)),
            "Pre[-10d,-1d]": float(np.median(p10_vals)),
            "Pre[-5d,-1d]": float(np.median(p5_vals)),
            "Cliffs_delta": cliffs_d,
            "p_MWU": p_val,
        })

    print(f"=== SUPERPOSED EPOCH ANALYSIS GAP-CLEANED (Background={bg_mask.sum()}g vs Pre-M>=3.5={pre10_mask.sum()}g) ===")
    print(pd.DataFrame(sea_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    valid = df[df["regime_id"] > 0].copy()
    base_rate = valid["target_m35_next7d"].mean()
    reg_names = {rid: lbl for rid, (_, lbl) in REGIME_COLORS.items()}
    valid["Regime"] = valid["regime_id"].map(reg_names)

    reg_tab = (
        valid.groupby("Regime")["target_m35_next7d"]
        .agg(Giorni="count", Eventi_7d="sum", Prob_M35_7d="mean")
        .reset_index()
    )
    reg_tab["Lift_vs_Base"] = reg_tab["Prob_M35_7d"] / max(base_rate, 1e-6)
    print(f"\n=== RISCHIO PROSPETTICO 7D GAP-CLEANED (Giorni classificati={len(valid)} | Base rate={base_rate:.1%}) ===")
    print(reg_tab.to_string(index=False, float_format=lambda v: f"{v:.4f}\n" if False else f"{v:.4f}"))


def shade_regimes(ax: plt.Axes, df: pd.DataFrame, alpha: float = 0.14) -> None:
    dates = df["date"].to_numpy()
    regs = df["regime_id"].to_numpy()
    for i in range(len(df) - 1):
        rid = int(regs[i])
        if rid in REGIME_COLORS:
            ax.axvspan(dates[i], dates[i + 1], color=REGIME_COLORS[rid][0], alpha=alpha, lw=0)


def overlay_events(ax: plt.Axes, ev_decl: pd.DataFrame, annotate: bool = False) -> None:
    y_top = ax.get_ylim()[1]
    for _, row in ev_decl.iterrows():
        mag = float(row["max_mag"])
        is_major = mag >= 4.5
        ax.axvline(
            row["ev_date"],
            color="#111111" if is_major else "#555555",
            linestyle="-" if is_major else "--",
            linewidth=1.35 if is_major else 0.85,
            alpha=0.85 if is_major else 0.55,
            zorder=5,
        )
        if annotate and is_major:
            ax.text(
                row["ev_date"],
                y_top,
                f" M{mag:.1f}",
                rotation=90,
                va="top",
                ha="left",
                fontsize=7.5,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
            )


def plot_full_timeseries(df: pd.DataFrame, ev_decl: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(16, 15), sharex=True, dpi=200)
    plt.subplots_adjust(hspace=0.14)

    # Pannello 1: Asse Spaziale - IQR tra tratte
    ax = axes[0]
    iqr_roll7 = df["spatial_iqr"].rolling(7, min_periods=4).mean()
    iqr_roll7 = iqr_roll7.where(df["is_observed"])
    ax.plot(df["date"], df["spatial_iqr"], color="#6baed6", lw=0.8, alpha=0.55, label="IQR giornaliero")
    ax.plot(df["date"], iqr_roll7, color="#08519c", lw=1.8, label="Media mobile 7d")
    shade_regimes(ax, df, alpha=0.16)
    overlay_events(ax, ev_decl, annotate=True)
    ax.set_ylabel("Spatial IQR\ndv/v (%)")
    ax.set_title("Campi Flegrei — Regimi Strutturali di Convergenza/Divergenza & Eventi M ≥ 3.5 (Gap-Cleaned)", fontsize=12.5, fontweight="bold", pad=12)
    regime_patches = [mpatches.Patch(color=c, alpha=0.35, label=lbl) for c, lbl in REGIME_COLORS.values()]
    ax.legend(handles=regime_patches, loc="upper left", ncol=2, fontsize=8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)

    # Pannello 2: Asse Spaziale - Convergenza 14d tra coppie
    ax = axes[1]
    ax.plot(df["date"], df["spatial_conv_14d"], color="#238b45", lw=1.5, label="Convergenza spaziale 14d (r medio 6 tratte)")
    ax.plot(df["date"], df["sp_med_causal"], color="#111111", ls=":", lw=1.1, label="Mediana espansiva causale")
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    shade_regimes(ax, df, alpha=0.10)
    overlay_events(ax, ev_decl, annotate=False)
    ax.set_ylabel("Spatial Conv.\n(r 14d)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)

    # Pannello 3: Asse Verticale - Convergenza Profondità vs Superficie
    ax = axes[2]
    ax.plot(df["date"], df["vert_conv_14d"], color="#6a51a3", lw=1.6, label="Convergenza verticale 14d (0.5–2 Hz vs 2–4 Hz)")
    ax.plot(df["date"], df["vt_med_causal"], color="#111111", ls=":", lw=1.1, label="Mediana espansiva causale")
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    shade_regimes(ax, df, alpha=0.10)
    overlay_events(ax, ev_decl, annotate=False)
    ax.set_ylabel("Vertical Conv.\n(r 14d)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)

    # Pannello 4: Asse Verticale - Differenziale normalizzato Deep - Surf
    ax = axes[3]
    ax.plot(df["date"], df["vert_div_z"], color="#d94801", lw=1.3, label="Divergenza verticale z (Deep - Surf, 30d)")
    ax.fill_between(df["date"], 0, df["vert_div_z"], where=(df["vert_div_z"] > 0), interpolate=False, color="#fd8d3c", alpha=0.28, label="Pressurizzazione profonda relativa (z > 0)")
    ax.axhline(0.0, color="gray", lw=0.9)
    overlay_events(ax, ev_decl, annotate=False)
    ax.set_ylabel("Vertical Div.\n(Δz 30d)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)

    # Pannello 5: Asse Reologico - Indice Danno Strutturale vs Deformazione Elastica
    ax = axes[4]
    ax.plot(df["date"], df["rheol_div_index"], color="#252525", lw=1.3, label="Indice reologico: z(decorr_deep) - |z(dv/v)|")
    ax.fill_between(df["date"], 0, df["rheol_div_index"], where=(df["rheol_div_index"] > 0), interpolate=False, color="#cb181d", alpha=0.25, label="Dominanza danno strutturale (> 0)")
    ax.fill_between(df["date"], 0, df["rheol_div_index"], where=(df["rheol_div_index"] <= 0), interpolate=False, color="#3182bd", alpha=0.18, label="Regime poroelastico reversibile (≤ 0)")
    ax.axhline(0.0, color="gray", lw=0.9)
    overlay_events(ax, ev_decl, annotate=False)
    ax.set_ylabel("Rheol. Index\n(z_dec - |z_dvv|)")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sea_and_zoom(df: pd.DataFrame, ev_decl: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(16, 10.5), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.30, wspace=0.22)

    # 1. Superposed Epoch Analysis [-15d, +7d]
    ax_sea = fig.add_subplot(gs[0, 0])
    lags = np.arange(-15, 8)
    s_indexed = df.set_index("date")
    vt_mat, iq_mat = [], []
    for ed in ev_decl["ev_date"]:
        win_dates = [ed + pd.Timedelta(days=int(k)) for k in lags]
        sub = s_indexed.reindex(win_dates)
        if sub["vert_conv_14d"].notna().sum() >= 10:
            vt_mat.append(sub["vert_conv_14d"].to_numpy())
            iq_mat.append(sub["spatial_iqr"].to_numpy())

    vt_arr = np.asarray(vt_mat)
    iq_arr = np.asarray(iq_mat)
    vt_med = np.nanmedian(vt_arr, axis=0)
    vt_q25, vt_q75 = np.nanpercentile(vt_arr, [25, 75], axis=0)

    ax_sea.plot(lags, vt_med, color="#6a51a3", lw=2.2, marker="o", ms=3.5, label="Convergenza Verticale 14d (mediana)")
    ax_sea.fill_between(lags, vt_q25, vt_q75, color="#6a51a3", alpha=0.18, label=f"IQR 25–75% ({len(vt_arr)} sequenze valide)")
    ax_sea.axvspan(-10, -1, color="#fc4e2a", alpha=0.10, label="Finestra precursore [-10d, -1d]")
    ax_sea.axvline(0, color="#111111", lw=1.4, ls="--", label="Mainshock M ≥ 3.5 (t = 0)")
    ax_sea.set_title("Superposed Epoch Analysis (Gap-Cleaned)", fontsize=11, fontweight="bold")
    ax_sea.set_xlabel("Giorni rispetto all'evento principale")
    ax_sea.set_ylabel("Vertical Conv. (r 14d)", color="#6a51a3")
    ax_sea.grid(True, linestyle=":", alpha=0.45)

    ax_sea2 = ax_sea.twinx()
    ax_sea2.plot(lags, np.nanmedian(iq_arr, axis=0), color="#08519c", lw=2.0, ls="-.", label="Spatial IQR (%) mediana")
    ax_sea2.set_ylabel("Spatial IQR (%)", color="#08519c")

    lines1, labels1 = ax_sea.get_legend_handles_labels()
    lines2, labels2 = ax_sea2.get_legend_handles_labels()
    ax_sea.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.8, frameon=True)

    # 2. Stratificazione prospettica a 7 giorni per regime
    ax_bar = fig.add_subplot(gs[0, 1])
    valid = df[df["regime_id"] > 0].copy()
    base_rate = valid["target_m35_next7d"].mean() * 100.0
    stats = (
        valid.groupby("regime_id")["target_m35_next7d"]
        .agg(n="count", prob=lambda s: s.mean() * 100.0)
        .reindex([1, 2, 3, 4])
    )
    short_labels = [
        "1. Convergenza\nGlobale",
        "2. Divergenza\nSpaziale",
        "3. Divergenza\nVerticale",
        "4. Divergenza\nDoppia",
    ]
    colors = [REGIME_COLORS[i][0] for i in [1, 2, 3, 4]]
    bars = ax_bar.bar(short_labels, stats["prob"], color=colors, edgecolor="#222222", alpha=0.88, width=0.58)
    ax_bar.axhline(base_rate, color="#111111", ls="--", lw=1.3, label=f"Climatologia base ({base_rate:.1f}%)")
    for bar, (_, row) in zip(bars, stats.iterrows()):
        lift = row["prob"] / base_rate
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.8,
            f"{row['prob']:.1f}%\n({lift:.2f}x | n={int(row['n'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_bar.set_ylim(0, max(stats["prob"]) * 1.25)
    ax_bar.set_ylabel("Probabilità evento M ≥ 3.5 nei 7d successivi (%)")
    ax_bar.set_title("Rischio Prospettico 7d per Regime (Gap-Cleaned)", fontsize=11, fontweight="bold")
    ax_bar.legend(loc="upper left", fontsize=8.5)
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.45)

    # 3. Zoom ad alta risoluzione su Settembre–Novembre 2026
    ax_z = fig.add_subplot(gs[1, :])
    z_df = df[df["date"] >= pd.Timestamp("2026-09-01")].copy()
    z_ev = ev_decl[ev_decl["ev_date"] >= pd.Timestamp("2026-09-01")].copy()

    ax_z.plot(z_df["date"], z_df["vert_conv_14d"], color="#6a51a3", lw=2.0, label="Vertical Conv. 14d (r)")
    ax_z.plot(z_df["date"], z_df["spatial_conv_14d"], color="#238b45", lw=1.7, label="Spatial Conv. 14d (r)")
    shade_regimes(ax_z, z_df, alpha=0.18)
    ax_z.axhline(0.0, color="gray", lw=0.8)

    y_hi = max(z_df["vert_conv_14d"].max(), z_df["spatial_conv_14d"].max())
    for _, row in z_ev.iterrows():
        mag = float(row["max_mag"])
        ax_z.axvline(row["ev_date"], color="#111111", ls="--", lw=1.25, zorder=5)
        ax_z.text(
            row["ev_date"],
            y_hi,
            f" {row['ev_date'].strftime('%d/%m')} M{mag:.1f}",
            rotation=90,
            va="top",
            ha="left",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    ax_z2 = ax_z.twinx()
    ax_z2.plot(z_df["date"], z_df["spatial_iqr"], color="#08519c", lw=1.6, ls="-.", label="Spatial IQR (%)")
    ax_z2.set_ylabel("Spatial IQR (%)", color="#08519c")

    ax_z.set_title("Focus Crisi Settembre–Novembre 2026 (Sequenze M 4.7 – M 5.5 & Transizioni di Regime)", fontsize=11.5, fontweight="bold")
    ax_z.set_ylabel("Correlazione mobile 14d (r)")
    ax_z.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_z.grid(True, linestyle=":", alpha=0.45)

    l1, lb1 = ax_z.get_legend_handles_labels()
    l2, lb2 = ax_z2.get_legend_handles_labels()
    ax_z.legend(l1 + l2, lb1 + lb2, loc="lower left", ncol=3, fontsize=8.5, frameon=True)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", type=Path, default=Path("data/db/seismic_output.duckdb"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/real_ingv/reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df, ev_df, ev_decl = load_regime_series(args.db_path)
    print_gap_cleaned_diagnostics(df, ev_decl)

    p_ts = args.out_dir / "divergence_regimes_timeseries.png"
    p_sea = args.out_dir / "divergence_sea_and_zoom.png"
    p_csv = args.out_dir / "divergence_regimes_daily.csv"

    plot_full_timeseries(df, ev_decl, p_ts)
    plot_sea_and_zoom(df, ev_decl, p_sea)
    df.to_csv(p_csv, index=False)

    print(f"\n✅ Grafico serie temporali gap-cleaned: {p_ts}")
    print(f"✅ Grafico SEA & Zoom Set-Nov 2026: {p_sea}")
    print(f"✅ Dataset regimi giornalieri ({len(df)}g calendario): {p_csv}")


if __name__ == "__main__":
    main()
