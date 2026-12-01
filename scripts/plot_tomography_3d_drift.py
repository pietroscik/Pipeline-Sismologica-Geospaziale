#!/usr/bin/env python3
"""Tomografia 2.5D della caldera dei Campi Flegrei e visualizzazione 3D
con regolarizzazione auto-scalata, anomalia spaziale relativa, gradiente
di drift e ipocentri sismici.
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


def geo_to_km(lon: np.ndarray | float, lat: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    x = (np.asarray(lon, dtype=np.float64) - LON0) * KM_PER_DEG_LON
    y = (np.asarray(lat, dtype=np.float64) - LAT0) * KM_PER_DEG_LAT
    return x, y


def load_data(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(db_path), read_only=True)
    tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}

    st_coords = dict(FALLBACK_STATIONS)
    if "stations" in tables:
        s_info = con.execute("DESCRIBE stations").fetchall()
        s_cols = [r[0] for r in s_info]
        code_c = next((c for c in s_cols if any(k in c.lower() for k in ("station", "code", "sta", "name"))), None)
        lat_c = next((c for c in s_cols if "lat" in c.lower()), None)
        lon_c = next((c for c in s_cols if "lon" in c.lower()), None)
        el_c = next((c for c in s_cols if any(k in c.lower() for k in ("elev", "alt"))), None)
        if code_c and lat_c and lon_c:
            q_el = f"COALESCE({el_c}, 100.0)" if el_c else "100.0"
            st_db = con.execute(f"SELECT {code_c} AS sta, {lat_c} AS lat, {lon_c} AS lon, {q_el} AS elev FROM stations").df()
            for _, r in st_db.iterrows():
                code = str(r["sta"]).strip().upper()
                if code in st_coords and pd.notna(r["lat"]) and pd.notna(r["lon"]):
                    st_coords[code] = (float(r["lat"]), float(r["lon"]), float(r["elev"]))

    stations_df = pd.DataFrame(
        [{"station": k, "lat": v[0], "lon": v[1], "elev_m": v[2]} for k, v in sorted(st_coords.items())]
    )
    stations_df["x_km"], stations_df["y_km"] = geo_to_km(stations_df["lon"], stations_df["lat"])

    pairs_df = con.execute(
        "SELECT CAST(date AS DATE) AS date, REPLACE(pair, '_', '-') AS pair, dv_v, cc "
        "FROM subsurface_dvv_pairs ORDER BY date, pair"
    ).df()
    pairs_df["date"] = pd.to_datetime(pairs_df["date"]).dt.normalize()

    dec_df = con.execute("SELECT * FROM dvv_decorrelation_daily ORDER BY date").df()
    dec_df["date"] = pd.to_datetime(dec_df["date"]).dt.normalize()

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
        SELECT
            CAST({t_col} AS TIMESTAMP) AS origin_time,
            CAST({t_col} AS DATE) AS date,
            CAST({m_col} AS DOUBLE) AS mag,
            CAST({lat_col} AS DOUBLE) AS lat,
            CAST({lon_col} AS DOUBLE) AS lon,
            CAST({dep_col} AS DOUBLE) AS depth_raw
        FROM catalog_events
        WHERE {m_col} >= 2.0
        ORDER BY origin_time
        -- NOTA: filtro SOLO per magnitudo, allineato a
        -- plot_divergence_regimes.py: i bbox spaziali ristretti usati in
        -- precedenza escludevano gli ipocentri M>=3.5 delle sequenze
        -- autunnali 2026 (M 4.7-5.5). catalog_events e' gia' limitato
        -- geograficamente dal bbox di download (stazioni flegree +/-0.15).
        """
    ).df()
    con.close()

    cat_df["date"] = pd.to_datetime(cat_df["date"]).dt.normalize()
    if not cat_df.empty and cat_df["depth_raw"].median() > 50.0:
        cat_df["depth_km"] = cat_df["depth_raw"] / 1000.0
    else:
        cat_df["depth_km"] = cat_df["depth_raw"]
    cat_df["depth_km"] = cat_df["depth_km"].clip(lower=0.05, upper=12.0)
    cat_df["x_km"], cat_df["y_km"] = geo_to_km(cat_df["lon"], cat_df["lat"])

    return stations_df, pairs_df, dec_df, cat_df


def build_tomography_operator(
    stations_df: pd.DataFrame,
    pair_names: list[str],
    nx: int = 48,
    ny: int = 44,
    sigma_perp_km: float = 1.05,
    sigma_par_km: float = 0.65,
    rel_damp: float = 0.06,
    rel_smooth: float = 0.85,
) -> dict[str, np.ndarray]:
    """Costruisce la matrice di sensitività coda-wave G e il Laplaciano 2D."""
    x_vec = np.linspace(-6.5, 5.5, nx)
    y_vec = np.linspace(-4.5, 4.5, ny)
    XX, YY = np.meshgrid(x_vec, y_vec)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    n_cells = pts.shape[0]

    sta_xy = {
        r["station"]: np.array([r["x_km"], r["y_km"]], dtype=np.float64)
        for _, r in stations_df.iterrows()
    }

    G = np.zeros((len(pair_names), n_cells), dtype=np.float64)
    for idx, pname in enumerate(pair_names):
        a, b = pname.replace("_", "-").split("-")
        pa, pb = sta_xy[a], sta_xy[b]
        ab = pb - pa
        len_ab = float(np.linalg.norm(ab))
        u_ab = ab / max(len_ab, 1e-6)

        ap = pts - pa
        proj = np.clip(ap @ u_ab, 0.0, len_ab)
        closest = pa + np.outer(proj, u_ab)
        d_perp = np.linalg.norm(pts - closest, axis=1)
        d_ell = np.linalg.norm(pts - pa, axis=1) + np.linalg.norm(pts - pb, axis=1) - len_ab

        w = np.exp(-0.5 * (d_perp / sigma_perp_km) ** 2) * np.exp(-0.5 * (d_ell / sigma_par_km))
        w_sum = w.sum()
        if w_sum > 0:
            G[idx] = w / w_sum

    L = np.zeros((n_cells, n_cells), dtype=np.float64)
    for iy in range(ny):
        for ix in range(nx):
            k = iy * nx + ix
            deg = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                jy, jx = iy + dy, ix + dx
                if 0 <= jy < ny and 0 <= jx < nx:
                    L[k, jy * nx + jx] = -1.0
                    deg += 1
            L[k, k] = float(deg)

    coverage = G.sum(axis=0).reshape(ny, nx)
    coverage_norm = coverage / max(coverage.max(), 1e-9)

    return {
        "x_vec": x_vec,
        "y_vec": y_vec,
        "XX": XX,
        "YY": YY,
        "G": G,
        "LTL": L.T @ L,
        "eye": np.eye(n_cells),
        "rel_damp": np.array(rel_damp),
        "rel_smooth": np.array(rel_smooth),
        "coverage_norm": coverage_norm,
    }


def invert_snapshot(
    d_vec: np.ndarray,
    op: dict[str, np.ndarray],
    *,
    remove_network_median: bool = False,
) -> tuple[np.ndarray, float]:
    """Inverte un vettore sulle coppie attive con regolarizzazione auto-scalata su G^T G."""
    valid = np.isfinite(d_vec)
    ny, nx = op["XX"].shape
    if valid.sum() < 2:
        return np.full((ny, nx), np.nan, dtype=np.float64), float("nan")

    Gv = op["G"][valid]
    dv = d_vec[valid]
    prior = float(np.median(dv))

    gram = Gv.T @ Gv
    scale_g = max(float(np.trace(gram)) / gram.shape[0], 1e-12)
    reg = (float(op["rel_damp"]) * scale_g) * op["eye"] + (float(op["rel_smooth"]) * scale_g) * op["LTL"]

    m_pert = np.linalg.solve(gram + reg, Gv.T @ (dv - prior))
    if remove_network_median:
        field = m_pert.reshape(ny, nx)
    else:
        field = (prior + m_pert).reshape(ny, nx)
    return field, prior


def compute_rolling_drift_slope(
    piv_df: pd.DataFrame,
    window_days: int = 14,
    min_obs: int = 7,
) -> pd.DataFrame:
    """Calcola il gradiente temporale (drift rate in % / settimana) su finestra causale."""
    full_idx = pd.date_range(piv_df.index.min(), piv_df.index.max(), freq="D", name="date")
    grid = piv_df.reindex(full_idx)
    vals = grid.to_numpy(dtype=np.float64)
    n_days, n_pairs = vals.shape
    slopes = np.full((n_days, n_pairs), np.nan, dtype=np.float64)

    t_local = np.arange(window_days, dtype=np.float64)
    for i in range(window_days - 1, n_days):
        win = vals[i - window_days + 1 : i + 1]
        for p in range(n_pairs):
            y = win[:, p]
            ok = np.isfinite(y)
            if ok.sum() >= min_obs and np.isfinite(y[-1]):
                t_ok = t_local[ok]
                y_ok = y[ok]
                t_c = t_ok - t_ok.mean()
                denom = np.dot(t_c, t_c)
                if denom > 0:
                    slopes[i, p] = (np.dot(t_c, y_ok - y_ok.mean()) / denom) * 7.0

    return pd.DataFrame(slopes, index=full_idx, columns=grid.columns)


def plot_2d_tomography_grid(
    op: dict[str, np.ndarray],
    stations_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    snapshots: list[tuple[str, pd.Timestamp, np.ndarray, float, np.ndarray]],
    out_path: Path,
) -> None:
    """Tavola 2x2 dell'anomalia spaziale relativa Δ(dv/v) + vettori di gradiente di drift."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12), dpi=200)
    plt.subplots_adjust(hspace=0.28, wspace=0.18)

    XX, YY = op["XX"], op["YY"]
    dx_km = float(op["x_vec"][1] - op["x_vec"][0])
    dy_km = float(op["y_vec"][1] - op["y_vec"][0])
    cov = op["coverage_norm"]

    all_vals = np.concatenate([m[np.isfinite(m)] for _, _, m, _, _ in snapshots])
    vmax = float(np.nanpercentile(np.abs(all_vals), 97))
    vmax = max(vmax, 0.08)

    for ax, (title, dt, field_anom, net_med, field_drift) in zip(axes.ravel(), snapshots):
        field_masked = np.where(cov >= 0.04, field_anom, np.nan)
        im = ax.pcolormesh(
            XX, YY, field_masked,
            cmap="RdBu", vmin=-vmax, vmax=vmax, shading="auto", alpha=0.92
        )
        cs = ax.contour(
            XX, YY, field_masked,
            levels=np.linspace(-vmax * 0.85, vmax * 0.85, 7),
            colors="#222222", linewidths=0.55, alpha=0.45
        )
        ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.2f")

        # Vettori gradiente spaziale del drift rate scalati in coordinate mappa (km)
        drift_masked = np.where(cov >= 0.08, field_drift, np.nan)
        gy, gx = np.gradient(drift_masked, dy_km, dx_km)
        step = 3
        sub_gx = gx[::step, ::step]
        sub_gy = gy[::step, ::step]
        g_mag = np.hypot(sub_gx, sub_gy)
        g_p90 = float(np.nanpercentile(g_mag[np.isfinite(g_mag)], 90)) if np.isfinite(g_mag).any() else 0.02
        q_scale = max(g_p90, 1e-4) / 0.85  # freccia p90 lunga 0.85 km sulla mappa

        ax.quiver(
            XX[::step, ::step], YY[::step, ::step],
            sub_gx, sub_gy,
            angles="xy", scale_units="xy", scale=q_scale,
            color="#111111", alpha=0.78, width=0.0038, headwidth=3.8, zorder=5
        )

        for p1, p2 in [
            ("CAAM", "CBAG"), ("CAAM", "CAWE"), ("CAAM", "CNIS"),
            ("CAAM", "CBAC"), ("CAWE", "CBAG"), ("CPIS", "CBAG"),
        ]:
            s1 = stations_df[stations_df["station"] == p1].iloc[0]
            s2 = stations_df[stations_df["station"] == p2].iloc[0]
            ax.plot([s1["x_km"], s2["x_km"]], [s1["y_km"], s2["y_km"]], color="#333333", ls="--", lw=0.7, alpha=0.45)

        ax.scatter(
            stations_df["x_km"], stations_df["y_km"],
            marker="^", s=65, facecolor="#ffd92f", edgecolor="#111111", lw=1.1, zorder=6
        )
        for _, sr in stations_df.iterrows():
            ax.text(sr["x_km"] + 0.14, sr["y_km"] + 0.12, sr["station"], fontsize=7.5, fontweight="bold", color="#111111")

        ev_sub = cat_df[
            (cat_df["mag"] >= 3.5)
            & (cat_df["date"] >= dt - pd.Timedelta(days=7))
            & (cat_df["date"] <= dt + pd.Timedelta(days=3))
        ]
        if not ev_sub.empty:
            ax.scatter(
                ev_sub["x_km"], ev_sub["y_km"],
                s=(ev_sub["mag"] - 2.5) * 95, facecolor="#e31a1c", edgecolor="white", lw=1.1, zorder=7
            )

        ax.set_title(
            f"{title} ({dt.strftime('%Y-%m-%d')})\nMediana rete dv/v: {net_med:+.3f}%",
            fontsize=10.2, fontweight="bold"
        )
        ax.set_xlabel("Est–Ovest rispetto a Pozzuoli (km)")
        ax.set_ylabel("Nord–Sud rispetto a Pozzuoli (km)")
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.35)
        cbar = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
        cbar.set_label("Anomalia spaziale Δ(dv/v) (%)")

    fig.suptitle(
        "Campi Flegrei — Tomografia Coda-Wave Δ(dv/v) (Anomalia Intra-Caldera) & Gradiente di Drift ∇(∂t dv/v)",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_3d_tomography_and_hypocenters(
    op: dict[str, np.ndarray],
    stations_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    dt_target: pd.Timestamp,
    field_surf_anom: np.ndarray,
    field_deep_drift: np.ndarray,
    out_png: Path,
    out_html: Path,
) -> None:
    """Genera plot 3D statico (Matplotlib) e interattivo (Plotly HTML) con z dinamico."""
    XX, YY = op["XX"], op["YY"]
    dx_km = float(op["x_vec"][1] - op["x_vec"][0])
    dy_km = float(op["y_vec"][1] - op["y_vec"][0])
    cov = op["coverage_norm"]

    z_surf_km = -0.45
    z_deep_km = -2.10

    surf_m = np.where(cov >= 0.04, field_surf_anom, np.nan)
    deep_m = np.where(cov >= 0.04, field_deep_drift, np.nan)
    gy, gx = np.gradient(np.where(cov >= 0.08, field_deep_drift, np.nan), dy_km, dx_km)

    ev_win = cat_df[
        (cat_df["date"] >= dt_target - pd.Timedelta(days=60))
        & (cat_df["date"] <= dt_target)
    ].copy()
    ev_major = ev_win[ev_win["mag"] >= 3.5]
    ev_minor = ev_win[ev_win["mag"] < 3.5]

    print(
        f"Eventi nel volume 3D ({(dt_target - pd.Timedelta(days=60)).date()} -> {dt_target.date()}): "
        f"totali M>=2.0 = {len(ev_win)} | M>=3.5 = {len(ev_major)} "
        f"(profondità: {ev_win['depth_km'].min():.2f}–{ev_win['depth_km'].max():.2f} km)"
        if not ev_win.empty else "Nessun evento nel volume 3D"
    )

    max_dep = float(ev_win["depth_km"].max()) if not ev_win.empty else 4.5
    z_floor = min(-4.8, -np.ceil(max_dep * 2.0) / 2.0 - 0.3)

    fig = plt.figure(figsize=(14, 10), dpi=200)
    ax = fig.add_subplot(111, projection="3d")

    norm_s = plt.Normalize(vmin=np.nanpercentile(surf_m, 5), vmax=np.nanpercentile(surf_m, 95))
    colors_s = plt.cm.YlOrRd(norm_s(np.nan_to_num(surf_m, nan=np.nanmedian(surf_m))))
    colors_s[..., 3] = np.where(np.isfinite(surf_m), 0.50, 0.0)
    ax.plot_surface(
        XX, YY, np.full_like(XX, z_surf_km),
        facecolors=colors_s, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False
    )

    dmax = max(float(np.nanpercentile(np.abs(deep_m), 95)), 0.05)
    norm_d = plt.Normalize(vmin=-dmax, vmax=dmax)
    colors_d = plt.cm.RdBu(norm_d(np.nan_to_num(deep_m, nan=0.0)))
    colors_d[..., 3] = np.where(np.isfinite(deep_m), 0.68, 0.0)
    ax.plot_surface(
        XX, YY, np.full_like(XX, z_deep_km),
        facecolors=colors_d, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False
    )

    step = 4
    Xq, Yq = XX[::step, ::step], YY[::step, ::step]
    Zq = np.full_like(Xq, z_deep_km + 0.04)
    Uq, Vq = gx[::step, ::step], gy[::step, ::step]
    Wq = np.zeros_like(Uq)
    ok_q = np.isfinite(Uq) & np.isfinite(Vq)
    ax.quiver(
        Xq[ok_q], Yq[ok_q], Zq[ok_q],
        Uq[ok_q], Vq[ok_q], Wq[ok_q],
        length=1.1, normalize=True, color="#111111", linewidth=1.0, alpha=0.82
    )

    ax.scatter(
        stations_df["x_km"], stations_df["y_km"], np.zeros(len(stations_df)),
        marker="^", s=75, color="#ffd92f", edgecolor="#111111", lw=1.1, zorder=10, label="Stazioni INGV (z=0)"
    )
    for _, sr in stations_df.iterrows():
        ax.plot([sr["x_km"], sr["x_km"]], [sr["y_km"], sr["y_km"]], [z_surf_km, 0.0], color="#444444", ls=":", lw=0.8)
        ax.text(sr["x_km"] + 0.12, sr["y_km"] + 0.10, 0.08, sr["station"], fontsize=7.5, fontweight="bold")

    if not ev_minor.empty:
        ax.scatter(
            ev_minor["x_km"], ev_minor["y_km"], -ev_minor["depth_km"],
            s=14, color="#555555", alpha=0.35, label="Sismicità M 2.0–3.4 (60d)"
        )
    if not ev_major.empty:
        ax.scatter(
            ev_major["x_km"], ev_major["y_km"], -ev_major["depth_km"],
            s=(ev_major["mag"] - 2.5) * 95, color="#b10026", edgecolor="white", lw=0.9, alpha=0.95,
            label="Mainshock M ≥ 3.5 (60d)"
        )
        for _, er in ev_major.iterrows():
            ax.plot(
                [er["x_km"], er["x_km"]], [er["y_km"], er["y_km"]], [-er["depth_km"], z_deep_km],
                color="#b10026", ls="--", lw=0.85, alpha=0.65
            )
            ax.text(
                er["x_km"] + 0.12, er["y_km"], -er["depth_km"],
                f"M{er['mag']:.1f}", fontsize=7.2, fontweight="bold", color="#b10026"
            )

    sm = plt.cm.ScalarMappable(cmap="RdBu", norm=norm_d)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.62, pad=0.06)
    cbar.set_label("Drift Gradient ∂t(dv/v) profondo (% / settimana)")

    ax.set_xlim(-6.5, 5.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_zlim(z_floor, 0.3)
    ax.set_xlabel("Est–Ovest da Pozzuoli (km)", labelpad=8)
    ax.set_ylabel("Nord–Sud da Pozzuoli (km)", labelpad=8)
    ax.set_zlabel("Profondità (km)", labelpad=8)
    ax.view_init(elev=24, azim=-58)
    ax.set_title(
        f"Modello Tomografico 3D & Gradiente di Drift — Campi Flegrei ({dt_target.strftime('%Y-%m-%d')})\n"
        "Strato sup. (-0.45 km): Decorr. 2–4 Hz | Strato prof. (-2.10 km): Drift dv/v 0.5–2 Hz + ∇Drift + Ipocentri",
        fontsize=11, fontweight="bold", pad=12
    )
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    try:
        import plotly.graph_objects as go

        fig_3d = go.Figure()
        fig_3d.add_trace(
            go.Surface(
                x=XX, y=YY, z=np.full_like(XX, z_surf_km),
                surfacecolor=surf_m, colorscale="YlOrRd", opacity=0.58,
                name="Shallow Decorr (2-4 Hz, -0.45 km)",
                colorbar=dict(title="Decorr Shallow", x=1.02, len=0.42, y=0.78),
            )
        )
        fig_3d.add_trace(
            go.Surface(
                x=XX, y=YY, z=np.full_like(XX, z_deep_km),
                surfacecolor=deep_m, colorscale="RdBu", cmin=-dmax, cmax=dmax, opacity=0.78,
                name="Deep Drift Rate (0.5-2 Hz, -2.10 km)",
                colorbar=dict(title="Drift (%/sett)", x=1.02, len=0.42, y=0.25),
            )
        )
        fig_3d.add_trace(
            go.Cone(
                x=Xq[ok_q], y=Yq[ok_q], z=np.full(ok_q.sum(), z_deep_km + 0.05),
                u=Uq[ok_q], v=Vq[ok_q], w=np.zeros(ok_q.sum()),
                sizemode="scaled", sizeref=0.45, colorscale="Greys", showscale=False,
                name="Vettori Gradiente Drift ∇(∂t dv/v)",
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
                    text=[
                        f"{r['origin_time']} | M{r['mag']:.1f} | z={r['depth_km']:.2f} km"
                        for _, r in ev_win.iterrows()
                    ],
                    marker=dict(
                        size=np.clip((ev_win["mag"] - 1.8) * 4.5, 3, 18),
                        color=ev_win["mag"], colorscale="Plasma", opacity=0.88,
                    ),
                    name="Ipocentri Catalogo (60d)",
                )
            )

        fig_3d.update_layout(
            title=f"Tomografia 3D & Gradiente di Drift — Campi Flegrei ({dt_target.strftime('%Y-%m-%d')})",
            scene=dict(
                xaxis_title="Est–Ovest da Pozzuoli (km)",
                yaxis_title="Nord–Sud da Pozzuoli (km)",
                zaxis_title="Profondità (km)",
                zaxis=dict(range=[z_floor, 0.3]),
                aspectmode="manual",
                aspectratio=dict(x=1.2, y=1.0, z=0.7),
            ),
            margin=dict(l=0, r=0, b=0, t=45),
        )
        fig_3d.write_html(str(out_html))
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", type=Path, default=Path("data/db/seismic_output.duckdb"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/real_ingv/reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stations_df, pairs_df, dec_df, cat_df = load_data(args.db_path)

    piv_dvv = pairs_df.pivot_table(index="date", columns="pair", values="dv_v", aggfunc="median").sort_index()
    pair_names = list(piv_dvv.columns)
    piv_drift = compute_rolling_drift_slope(piv_dvv, window_days=14, min_obs=7)

    surf_cols = {}
    for pname in pair_names:
        c_dash = f"decorr_surf_{pname}"
        c_under = f"decorr_surf_{pname.replace('-', '_')}"
        col = c_dash if c_dash in dec_df.columns else (c_under if c_under in dec_df.columns else None)
        if col:
            surf_cols[pname] = dec_df.set_index("date")[col]
    piv_surf_dec = pd.DataFrame(surf_cols).reindex(piv_dvv.index)

    op = build_tomography_operator(stations_df, pair_names)

    last_dt = piv_dvv.index.max()
    target_epochs = [
        ("1. Regime di Calibrazione", pd.Timestamp("2025-03-10")),
        ("2. Innesco Crisi Autunno 2026", pd.Timestamp("2026-09-12")),
        ("3. Sequenza M 5.5 – M 5.4", pd.Timestamp("2026-10-23")),
        ("4. Stato Attuale & Drift Gradient", last_dt),
    ]

    snapshots = []
    for label, req_dt in target_epochs:
        avail_idx = piv_dvv.index[piv_dvv.index <= req_dt]
        dt_use = avail_idx.max() if len(avail_idx) else piv_dvv.index.min()
        d_vec = piv_dvv.loc[dt_use - pd.Timedelta(days=4) : dt_use].mean(axis=0).reindex(pair_names).to_numpy()
        g_vec = piv_drift.loc[dt_use].reindex(pair_names).to_numpy()
        field_anom, net_med = invert_snapshot(d_vec, op, remove_network_median=True)
        field_drift, _ = invert_snapshot(g_vec, op, remove_network_median=False)
        snapshots.append((label, dt_use, field_anom, net_med, field_drift))

    p_2d = args.out_dir / "tomography_2d_drift_evolution.png"
    plot_2d_tomography_grid(op, stations_df, cat_df, snapshots, p_2d)

    surf_vec = piv_surf_dec.loc[last_dt - pd.Timedelta(days=4) : last_dt].mean(axis=0).reindex(pair_names).to_numpy()
    deep_drift_vec = piv_drift.loc[last_dt].reindex(pair_names).to_numpy()
    field_surf_3d, _ = invert_snapshot(surf_vec, op, remove_network_median=False)
    field_deep_drift_3d, _ = invert_snapshot(deep_drift_vec, op, remove_network_median=False)

    p_3d_png = args.out_dir / "tomography_3d_drift.png"
    p_3d_html = args.out_dir / "tomography_3d_drift.html"
    plot_3d_tomography_and_hypocenters(
        op, stations_df, cat_df, last_dt, field_surf_3d, field_deep_drift_3d, p_3d_png, p_3d_html
    )

    print(f"✅ Tomografia 2D Δ(dv/v) + Vettori Drift: {p_2d}")
    print(f"✅ Tomografia 3D + Ipocentri (PNG): {p_3d_png}")
    if p_3d_html.exists():
        print(f"✅ Modello 3D Interattivo (HTML): {p_3d_html}")


if __name__ == "__main__":
    main()
