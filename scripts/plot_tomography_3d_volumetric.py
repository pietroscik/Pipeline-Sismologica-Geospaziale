#!/usr/bin/env python3
"""Inversione tomografica volumetrica 3D (multi-banda & multi-lapse-time)
della caldera dei Campi Flegrei con sezioni verticali ortogonali (Fence Diagram),
isosuperfici 3D del gradiente di drift e ipocentri sismici.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FALLBACK_STATIONS: dict[str, tuple[float, float, float]] = {
    "CAAM": (40.8200, 14.1420, 170.0),
    "CAWE": (40.8367, 14.1450, 145.0),
    "CBAC": (40.8115, 14.0807, 115.0),
    "CBAG": (40.8130, 14.1670, 35.0),
    "CNIS": (40.7960, 14.1630, 75.0),
    "CPIS": (40.8292, 14.1472, 95.0),
}

LON0, LAT0 = 14.1350, 40.8230
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320 * np.cos(np.radians(LAT0))

# Canali (banda, coda_min, coda_max, z_peak_km, sigma_z_km, sigma_perp_km, diff_radius_km)
DEPTH_CHANNELS = [
    ("surf", 4.0, 10.0, -0.40, 0.35, 0.85, 0.55),
    ("surf", 10.0, 20.0, -0.95, 0.50, 1.05, 0.85),
    ("deep", 5.0, 12.0, -1.65, 0.65, 1.15, 0.95),
    ("deep", 12.0, 18.5, -2.55, 0.80, 1.35, 1.25),
    ("deep", 18.5, 24.5, -3.45, 0.95, 1.55, 1.55),
]


def geo_to_km(lon: np.ndarray | float, lat: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    x = (np.asarray(lon, dtype=np.float64) - LON0) * KM_PER_DEG_LON
    y = (np.asarray(lat, dtype=np.float64) - LAT0) * KM_PER_DEG_LAT
    return x, y


def stretch_channel_series(
    ccf: np.ndarray,
    lags: np.ndarray,
    coda_min: float,
    coda_max: float,
    stack_days: int = 5,
    baseline_days: int = 90,
    min_cc: float = 0.45,
) -> np.ndarray:
    """Calcola dv/v (%) causale su una specifica finestra di coda [coda_min, coda_max]."""
    n_days, n_pairs, _ = ccf.shape
    mask = (np.abs(lags) >= coda_min) & (np.abs(lags) <= coda_max)
    t_coda = lags[mask]
    eps_grid = np.linspace(-0.008, 0.008, 161)

    dvv_out = np.full((n_days, n_pairs), np.nan, dtype=np.float64)
    base_end = min(baseline_days, n_days)

    for p in range(n_pairs):
        active_b = np.any(ccf[:base_end, p] != 0.0, axis=1)
        if not active_b.any():
            continue
        ref_full = ccf[:base_end, p][active_b].mean(axis=0)
        ref_c = ref_full[mask]
        ref_c = ref_c - ref_c.mean()
        ref_norm = float(np.linalg.norm(ref_c))
        if ref_norm < 1e-12:
            continue

        for i in range(n_days):
            if not np.any(ccf[i, p] != 0.0):
                continue
            lo = max(0, i - stack_days + 1)
            win = ccf[lo : i + 1, p]
            act = np.any(win != 0.0, axis=1)
            cur = win[act].mean(axis=0)

            best_cc, best_eps = -np.inf, 0.0
            for eps in eps_grid:
                cur_s = np.interp(t_coda * (1.0 - eps), lags, cur)
                cur_s = cur_s - cur_s.mean()
                denom = float(np.linalg.norm(cur_s)) * ref_norm
                if denom > 1e-12:
                    cc = float(np.dot(ref_c, cur_s) / denom)
                    if cc > best_cc:
                        best_cc, best_eps = cc, float(eps)
            if best_cc >= min_cc:
                dvv_out[i, p] = -best_eps * 100.0
    return dvv_out


def rolling_slope_3d_obs(
    days_dt: pd.DatetimeIndex,
    dvv_mat: np.ndarray,
    window_days: int = 14,
    min_obs: int = 7,
) -> pd.DataFrame:
    """Pendenza OLS causale (% / settimana) reindicizzata su calendario continuo."""
    full_idx = pd.date_range(days_dt.min(), days_dt.max(), freq="D", name="date")
    df_raw = pd.DataFrame(dvv_mat, index=days_dt).reindex(full_idx)
    vals = df_raw.to_numpy(dtype=np.float64)
    n_days, n_obs = vals.shape
    slopes = np.full((n_days, n_obs), np.nan, dtype=np.float64)

    t_loc = np.arange(window_days, dtype=np.float64)
    for i in range(window_days - 1, n_days):
        win = vals[i - window_days + 1 : i + 1]
        for c in range(n_obs):
            y = win[:, c]
            ok = np.isfinite(y)
            if ok.sum() >= min_obs and np.isfinite(y[-1]):
                t_ok = t_loc[ok]
                y_ok = y[ok]
                tc = t_ok - t_ok.mean()
                den = float(np.dot(tc, tc))
                if den > 0:
                    slopes[i, c] = (float(np.dot(tc, y_ok - y_ok.mean())) / den) * 7.0
    return pd.DataFrame(slopes, index=full_idx)


def build_3d_tomography_operator(
    stations_df: pd.DataFrame,
    pair_names: list[str],
    nx: int = 28,
    ny: int = 24,
    nz: int = 18,
    rel_damp: float = 0.05,
    rel_smooth_h: float = 0.90,
    rel_smooth_z: float = 0.65,
) -> dict[str, np.ndarray]:
    """Costruisce la matrice di sensitività volumetrica 3D G e il Laplaciano 3D anisotropo."""
    x_vec = np.linspace(-6.0, 5.0, nx)
    y_vec = np.linspace(-4.2, 4.2, ny)
    z_vec = np.linspace(0.0, -4.5, nz)  # 0 km -> -4.5 km

    ZZ, YY, XX = np.meshgrid(z_vec, y_vec, x_vec, indexing="ij")
    pts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
    n_vox = pts.shape[0]

    sta_xy = {
        r["station"]: np.array([r["x_km"], r["y_km"]], dtype=np.float64)
        for _, r in stations_df.iterrows()
    }

    n_ch = len(DEPTH_CHANNELS)
    n_pairs = len(pair_names)
    G = np.zeros((n_ch * n_pairs, n_vox), dtype=np.float64)

    row_idx = 0
    for _, _, _, z_peak, sig_z, sig_perp, r_diff in DEPTH_CHANNELS:
        w_z = np.exp(-0.5 * ((pts[:, 2] - z_peak) / sig_z) ** 2)
        for pname in pair_names:
            a, b = pname.replace("_", "-").split("-")
            pa, pb = sta_xy[a], sta_xy[b]
            ab = pb - pa
            len_ab = float(np.linalg.norm(ab))
            u_ab = ab / max(len_ab, 1e-6)

            ap = pts[:, :2] - pa
            proj = np.clip(ap @ u_ab, 0.0, len_ab)
            closest = pa + np.outer(proj, u_ab)
            d_perp = np.linalg.norm(pts[:, :2] - closest, axis=1)
            d_ell = np.linalg.norm(pts[:, :2] - pa, axis=1) + np.linalg.norm(pts[:, :2] - pb, axis=1) - len_ab

            w_xy = np.exp(-0.5 * (d_perp / sig_perp) ** 2) * np.exp(-0.5 * (d_ell / r_diff))
            w = w_xy * w_z
            w_sum = float(w.sum())
            if w_sum > 0:
                G[row_idx] = w / w_sum
            row_idx += 1

    # Laplaciano 3D separato in componente orizzontale (Lh) e verticale (Lz)
    Lh = np.zeros((n_vox, n_vox), dtype=np.float64)
    Lz = np.zeros((n_vox, n_vox), dtype=np.float64)

    def vox_id(iz: int, iy: int, ix: int) -> int:
        return (iz * ny + iy) * nx + ix

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                k = vox_id(iz, iy, ix)
                deg_h = 0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    jy, jx = iy + dy, ix + dx
                    if 0 <= jy < ny and 0 <= jx < nx:
                        Lh[k, vox_id(iz, jy, jx)] = -1.0
                        deg_h += 1
                Lh[k, k] = float(deg_h)

                deg_z = 0
                for dz in (-1, 1):
                    jz = iz + dz
                    if 0 <= jz < nz:
                        Lz[k, vox_id(jz, iy, ix)] = -1.0
                        deg_z += 1
                Lz[k, k] = float(deg_z)

    cov_3d = G.sum(axis=0).reshape(nz, ny, nx)
    cov_norm = cov_3d / max(float(cov_3d.max()), 1e-9)

    return {
        "x_vec": x_vec,
        "y_vec": y_vec,
        "z_vec": z_vec,
        "XX": XX,
        "YY": YY,
        "ZZ": ZZ,
        "G": G,
        "reg_base": rel_damp * np.eye(n_vox) + rel_smooth_h * (Lh.T @ Lh) + rel_smooth_z * (Lz.T @ Lz),
        "cov_norm": cov_norm,
    }


def invert_3d_field(d_vec: np.ndarray, op: dict[str, np.ndarray]) -> np.ndarray:
    valid = np.isfinite(d_vec)
    nz, ny, nx = op["XX"].shape
    if valid.sum() < 4:
        return np.full((nz, ny, nx), np.nan, dtype=np.float64)

    Gv = op["G"][valid]
    dv = d_vec[valid]
    prior = float(np.median(dv))

    gram = Gv.T @ Gv
    scale_g = max(float(np.trace(gram)) / gram.shape[0], 1e-12)
    m_pert = np.linalg.solve(gram + scale_g * op["reg_base"], Gv.T @ (dv - prior))
    return (prior + m_pert).reshape(nz, ny, nx)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", type=Path, default=Path("data/db/seismic_output.duckdb"))
    parser.add_argument("--cache-deep", type=Path, default=Path("runs/real_ingv/ccf_cache/ccf_6pairs_0.5_2.0Hz.npz"))
    parser.add_argument("--cache-surf", type=Path, default=Path("runs/real_ingv/ccf_cache/ccf_6pairs_2.0_4.0Hz.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/real_ingv/reports"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carica cache CCF deep & surf
    import sys
    for label, p in (("deep", args.cache_deep), ("surf", args.cache_surf)):
        if not p.exists():
            logger.warning(f"Cache {label} mancante: {p} — salto tomografia volumetrica.")
            sys.exit(0)
    with np.load(args.cache_deep, allow_pickle=False) as zd:
        days_d = [str(d) for d in zd["days"]]
        ccf_d = np.asarray(zd["ccf"], dtype=np.float64)
        pair_names = [str(p) for p in zd["pairs"]]
    with np.load(args.cache_surf, allow_pickle=False) as zs:
        days_s = [str(d) for d in zs["days"]]
        ccf_s = np.asarray(zs["ccf"], dtype=np.float64)

    common_days = sorted(set(days_d).intersection(days_s))
    idx_d = [days_d.index(d) for d in common_days]
    idx_s = [days_s.index(d) for d in common_days]
    ccf_d = ccf_d[idx_d]
    ccf_s = ccf_s[idx_s]
    days_dt = pd.to_datetime(common_days, format="%Y%m%d")

    half_span = (ccf_d.shape[2] - 1) / (2.0 * 20.0)
    lags = np.linspace(-half_span, half_span, ccf_d.shape[2], dtype=np.float64)

    # 2. Estrazione dv/v sui 5 canali profondità-frequenza (30 serie)
    print("Estrazione dv/v su 5 canali profondità-frequenza (0 -> -4.5 km)...")
    ch_mats = []
    for band, cmin, cmax, *_ in DEPTH_CHANNELS:
        src_ccf = ccf_s if band == "surf" else ccf_d
        ch_mats.append(stretch_channel_series(src_ccf, lags, cmin, cmax))
    obs_dvv = np.hstack(ch_mats)  # (N_days, 30)
    drift_df = rolling_slope_3d_obs(days_dt, obs_dvv, window_days=14, min_obs=7)

    # 3. Carica stazioni e ipocentri da DuckDB
    con = duckdb.connect(str(args.db_path), read_only=True)
    stations_df = pd.DataFrame(
        [{"station": k, "lat": v[0], "lon": v[1], "elev_m": v[2]} for k, v in sorted(FALLBACK_STATIONS.items())]
    )
    stations_df["x_km"], stations_df["y_km"] = geo_to_km(stations_df["lon"], stations_df["lat"])

    c_info = con.execute("DESCRIBE catalog_events").fetchall()
    num_types = ("DOUBLE", "FLOAT", "DECIMAL", "REAL", "INT")
    t_col = next(r[0] for r in c_info if any(k in r[0].lower() for k in ("time", "orig", "timestamp", "date")))
    m_col = next(
        r[0] for r in c_info
        if any(dt in r[1].upper() for dt in num_types)
        and any(k in r[0].lower() for k in ("mag", "ml", "md"))
        and "type" not in r[0].lower()
    )
    lat_col = next(r[0] for r in c_info if "lat" in r[0].lower())
    lon_col = next(r[0] for r in c_info if "lon" in r[0].lower())
    dep_col = next(r[0] for r in c_info if "dep" in r[0].lower())

    cat_df = con.execute(
        f"""
        SELECT CAST({t_col} AS TIMESTAMP) AS origin_time, CAST({t_col} AS DATE) AS date,
               CAST({m_col} AS DOUBLE) AS mag, CAST({lat_col} AS DOUBLE) AS lat,
               CAST({lon_col} AS DOUBLE) AS lon, CAST({dep_col} AS DOUBLE) AS depth_raw
        FROM catalog_events
        WHERE {m_col} >= 2.0
        -- NOTA: filtro SOLO per magnitudo, allineato a
        -- plot_divergence_regimes.py: i bbox spaziali ristretti usati in
        -- precedenza escludevano gli ipocentri M>=3.5 delle sequenze
        -- autunnali 2026 (M 4.7-5.5). catalog_events e' gia' limitato
        -- geograficamente dal bbox di download (stazioni flegree +/-0.15).
        """
    ).df()
    con.close()

    cat_df["date"] = pd.to_datetime(cat_df["date"]).dt.normalize()
    cat_df["depth_km"] = (cat_df["depth_raw"] / 1000.0 if cat_df["depth_raw"].median() > 50.0 else cat_df["depth_raw"]).clip(0.05, 6.0)
    cat_df["x_km"], cat_df["y_km"] = geo_to_km(cat_df["lon"], cat_df["lat"])

    # 4. Inversione volumetrica 3D
    op = build_3d_tomography_operator(stations_df, pair_names)
    last_dt = drift_df.index.max()
    # Media sugli ultimi 3 giorni validi per stabilizzare il volume istantaneo
    d_3d = drift_df.loc[last_dt - pd.Timedelta(days=2) : last_dt].mean(axis=0).to_numpy()
    vol_drift = invert_3d_field(d_3d, op)
    vol_masked = np.where(op["cov_norm"] >= 0.05, vol_drift, np.nan)

    # 5. Export modello 3D volumetrico (Fence Diagram + Isosuperfici + Sezioni Verticali 2D)
    XX, YY, ZZ = op["XX"], op["YY"], op["ZZ"]
    x_vec, y_vec, z_vec = op["x_vec"], op["y_vec"], op["z_vec"]
    vmax = max(float(np.nanpercentile(np.abs(vol_masked), 96)), 0.05)

    # Indici delle due sezioni verticali incrociate su Solfatara/Pozzuoli (x ≈ 0.8 km, y ≈ -0.2 km)
    ix_cut = int(np.argmin(np.abs(x_vec - 0.8)))
    iy_cut = int(np.argmin(np.abs(y_vec - (-0.2))))

    ev_win = cat_df[(cat_df["date"] >= last_dt - pd.Timedelta(days=60)) & (cat_df["date"] <= last_dt)]
    ev_maj = ev_win[ev_win["mag"] >= 3.5]

    # --- A. TAVOLA DIAGNOSTICA SEZIONI VERTICALI + PIANTA (PNG) ---
    fig = plt.figure(figsize=(16, 10), dpi=200)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.22)

    # Sezione verticale W-E (y = -0.2 km, z: 0 -> -4.5 km)
    ax_we = fig.add_subplot(gs[0, 0])
    im1 = ax_we.pcolormesh(x_vec, z_vec, vol_masked[:, iy_cut, :], cmap="RdBu", vmin=-vmax, vmax=vmax, shading="auto")
    ax_we.contour(x_vec, z_vec, vol_masked[:, iy_cut, :], levels=7, colors="#222222", linewidths=0.5, alpha=0.45)
    ev_we = ev_win[np.abs(ev_win["y_km"] - y_vec[iy_cut]) <= 1.5]
    ax_we.scatter(ev_we["x_km"], -ev_we["depth_km"], s=14, color="#333333", alpha=0.45, label="Ipocentri (±1.5 km)")
    ev_we_m = ev_maj[np.abs(ev_maj["y_km"] - y_vec[iy_cut]) <= 2.0]
    ax_we.scatter(ev_we_m["x_km"], -ev_we_m["depth_km"], s=75, color="#b10026", edgecolor="white", zorder=6, label="M ≥ 3.5")
    ax_we.set_title(f"Sezione Verticale Est–Ovest (Y = {y_vec[iy_cut]:+.2f} km)", fontweight="bold")
    ax_we.set_xlabel("Est–Ovest da Pozzuoli (km)")
    ax_we.set_ylabel("Profondità (km)")
    ax_we.legend(loc="lower left", fontsize=8)
    plt.colorbar(im1, ax=ax_we, label="Drift ∂t(dv/v) (%/sett)")

    # Sezione verticale S-N (x = +0.8 km, z: 0 -> -4.5 km)
    ax_sn = fig.add_subplot(gs[0, 1])
    im2 = ax_sn.pcolormesh(y_vec, z_vec, vol_masked[:, :, ix_cut], cmap="RdBu", vmin=-vmax, vmax=vmax, shading="auto")
    ax_sn.contour(y_vec, z_vec, vol_masked[:, :, ix_cut], levels=7, colors="#222222", linewidths=0.5, alpha=0.45)
    ev_sn = ev_win[np.abs(ev_win["x_km"] - x_vec[ix_cut]) <= 1.5]
    ax_sn.scatter(ev_sn["y_km"], -ev_sn["depth_km"], s=14, color="#333333", alpha=0.45)
    ev_sn_m = ev_maj[np.abs(ev_maj["x_km"] - x_vec[ix_cut]) <= 2.0]
    ax_sn.scatter(ev_sn_m["y_km"], -ev_sn_m["depth_km"], s=75, color="#b10026", edgecolor="white", zorder=6)
    ax_sn.set_title(f"Sezione Verticale Sud–Nord (X = {x_vec[ix_cut]:+.2f} km)", fontweight="bold")
    ax_sn.set_xlabel("Sud–Nord da Pozzuoli (km)")
    ax_sn.set_ylabel("Profondità (km)")
    plt.colorbar(im2, ax=ax_sn, label="Drift ∂t(dv/v) (%/sett)")

    # Vista 3D Fence Diagram (sezioni verticali ortogonali + nuvola ipocentri)
    ax3 = fig.add_subplot(gs[1, :], projection="3d")
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)

    # Parete W-E in 3D
    Xw, Zw = np.meshgrid(x_vec, z_vec)
    Yw = np.full_like(Xw, y_vec[iy_cut])
    Cw = plt.cm.RdBu(norm(np.nan_to_num(vol_masked[:, iy_cut, :], nan=0.0)))
    Cw[..., 3] = np.where(np.isfinite(vol_masked[:, iy_cut, :]), 0.78, 0.0)
    ax3.plot_surface(Xw, Yw, Zw, facecolors=Cw, rstride=1, cstride=1, linewidth=0, shade=False)

    # Parete S-N in 3D
    Ys, Zs = np.meshgrid(y_vec, z_vec)
    Xs = np.full_like(Ys, x_vec[ix_cut])
    Cs = plt.cm.RdBu(norm(np.nan_to_num(vol_masked[:, :, ix_cut], nan=0.0)))
    Cs[..., 3] = np.where(np.isfinite(vol_masked[:, :, ix_cut]), 0.78, 0.0)
    ax3.plot_surface(Xs, Ys, Zs, facecolors=Cs, rstride=1, cstride=1, linewidth=0, shade=False)

    # Stazioni e ipocentri
    ax3.scatter(stations_df["x_km"], stations_df["y_km"], np.zeros(len(stations_df)), marker="^", s=70, color="#ffd92f", edgecolor="black", zorder=10, label="Stazioni INGV (z=0)")
    for _, sr in stations_df.iterrows():
        ax3.text(sr["x_km"] + 0.1, sr["y_km"] + 0.1, 0.08, sr["station"], fontsize=7.5, fontweight="bold")
    ax3.scatter(ev_win["x_km"], ev_win["y_km"], -ev_win["depth_km"], s=14, color="#444444", alpha=0.35, label="Ipocentri M 2.0–3.4")
    if not ev_maj.empty:
        ax3.scatter(ev_maj["x_km"], ev_maj["y_km"], -ev_maj["depth_km"], s=85, color="#b10026", edgecolor="white", zorder=11, label="Mainshock M ≥ 3.5")

    sm = plt.cm.ScalarMappable(cmap="RdBu", norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax3, shrink=0.65, pad=0.05, label="Drift Volumetrico ∂t(dv/v) (%/sett)")
    ax3.set_xlim(-6.0, 5.0)
    ax3.set_ylim(-4.2, 4.2)
    ax3.set_zlim(-4.5, 0.2)
    ax3.set_xlabel("Est–Ovest (km)")
    ax3.set_ylabel("Nord–Sud (km)")
    ax3.set_zlabel("Profondità (km)")
    ax3.view_init(elev=22, azim=-52)
    ax3.set_title(f"Tomografia Volumetrica 3D (Sezioni Ortogonali & Ipocentri) — {last_dt.strftime('%Y-%m-%d')}", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8)

    p_png = args.out_dir / "tomography_3d_volumetric_fence.png"
    fig.savefig(p_png, bbox_inches="tight")
    plt.close(fig)

    # --- B. MODELLO 3D VOLUMETRICO INTERATTIVO CON ISOSUPERFICI (HTML) ---
    p_html = args.out_dir / "tomography_3d_volumetric.html"
    try:
        import plotly.graph_objects as go

        vol_clean = np.nan_to_num(vol_masked, nan=0.0)
        fig_3d = go.Figure()

        # Isosuperfici 3D volumetriche dei nuclei anomali
        fig_3d.add_trace(
            go.Isosurface(
                x=XX.ravel(), y=YY.ravel(), z=ZZ.ravel(),
                value=vol_clean.ravel(),
                isomin=-vmax * 0.85,
                isomax=vmax * 0.85,
                surface_count=5,
                opacity=0.28,
                colorscale="RdBu",
                caps=dict(x_show=False, y_show=False, z_show=False),
                colorbar=dict(title="Drift (%/sett)"),
                name="Isosuperfici Volumetriche 3D",
            )
        )

        # Sezione verticale W-E
        fig_3d.add_trace(
            go.Surface(
                x=Xw, y=Yw, z=Zw,
                surfacecolor=vol_masked[:, iy_cut, :],
                colorscale="RdBu", cmin=-vmax, cmax=vmax, opacity=0.88, showscale=False,
                name=f"Sezione Verticale W-E (Y={y_vec[iy_cut]:+.2f} km)",
            )
        )

        # Sezione verticale S-N
        fig_3d.add_trace(
            go.Surface(
                x=Xs, y=Ys, z=Zs,
                surfacecolor=vol_masked[:, :, ix_cut],
                colorscale="RdBu", cmin=-vmax, cmax=vmax, opacity=0.88, showscale=False,
                name=f"Sezione Verticale S-N (X={x_vec[ix_cut]:+.2f} km)",
            )
        )

        fig_3d.add_trace(
            go.Scatter3d(
                x=stations_df["x_km"], y=stations_df["y_km"], z=np.zeros(len(stations_df)),
                mode="markers+text", text=stations_df["station"], textposition="top center",
                marker=dict(size=7, symbol="diamond", color="#ffd92f", line=dict(color="black", width=1.5)),
                name="Stazioni INGV (z=0)",
            )
        )

        if not ev_win.empty:
            fig_3d.add_trace(
                go.Scatter3d(
                    x=ev_win["x_km"], y=ev_win["y_km"], z=-ev_win["depth_km"],
                    mode="markers",
                    text=[f"{r['origin_time']} | M{r['mag']:.1f} | z={r['depth_km']:.2f} km" for _, r in ev_win.iterrows()],
                    marker=dict(size=np.clip((ev_win["mag"] - 1.8) * 4.5, 3, 18), color=ev_win["mag"], colorscale="Plasma", opacity=0.9),
                    name="Ipocentri (0 -> -4.5 km)",
                )
            )

        fig_3d.update_layout(
            title=f"Tomografia Volumetrica 3D Continua (0 -> -4.5 km) — Campi Flegrei ({last_dt.strftime('%Y-%m-%d')})",
            scene=dict(
                xaxis_title="Est–Ovest da Pozzuoli (km)",
                yaxis_title="Nord–Sud da Pozzuoli (km)",
                zaxis_title="Profondità (km)",
                zaxis=dict(range=[-4.5, 0.2]),
                aspectmode="manual",
                aspectratio=dict(x=1.2, y=1.0, z=0.85),
            ),
            margin=dict(l=0, r=0, b=0, t=45),
        )
        fig_3d.write_html(str(p_html))
    except ImportError:
        pass

    print(f"✅ Tomografia Volumetrica 3D (Sezioni Ortogonali PNG): {p_png}")
    if p_html.exists():
        print(f"✅ Modello Volumetrico 3D Interattivo con Isosuperfici (HTML): {p_html}")


if __name__ == "__main__":
    main()
