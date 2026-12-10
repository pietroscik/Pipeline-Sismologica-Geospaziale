#!/usr/bin/env python3
"""Calcola il b-value (legge di Gutenberg-Richter) dai magnitudini REALI del catalogo.

Fonte dati (in ordine di priorita'):
1. --db-path: tabella catalog_events del DuckDB (magnitudini reali INGV,
   filtrate sul bbox dei Campi Flegrei). E' la modalita' corretta usata dal
   daily run: prima di questa PR il b-value veniva calcolato su --mag-col
   delta_seconds, un proxy degenere (banda 7.96-9.88 s) privo di relazione
   con la distribuzione di magnitudo.
2. catalog_csv posizionale: CSV con colonna di magnitudo (fallback per usi
   standalone, es. il vecchio CSV del proxy).

Stime:
- b AML (maximum likelihood, Aki 1965): b = log10(e) / (<M> - Mc) su M >= Mc
  (stimatore a varianza minima, standard in sismologia).
- Fit lineare classico su frequenza cumulativa binnata (per confronto e per
  il grafico Gutenberg-Richter).

Output:
- Report testuale (--output-file, es. b_value_report.txt)
- PNG (--output-png, es. b_value_gutenberg_richter.png) con: (1) legge G-R
  con fit, (2) serie rolling del b-value AML a finestra CAUSALE
  (--window-days, chiusa a destra: solo eventi precedenti, niente future
  leakage, pronta per usi ML).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Bbox Campi Flegrei per il filtro del catalogo (coerente con sync_ingv_catalog)
CF_BBOX = {"lat_min": 40.628, "lat_max": 41.035,
           "lon_min": 13.903, "lon_max": 14.347}

ROLLING_DEFAULT_DAYS = 7


def load_magnitudes(
    db_path: Optional[Path], catalog_csv: Optional[Path], mag_col: str
) -> pd.Series:
    """Magnitudini reali dal DuckDB, o colonna del CSV come fallback."""
    if db_path is not None and Path(db_path).exists():
        import duckdb

        con = duckdb.connect(str(db_path), read_only=True)
        df = con.execute(
            f"""
            SELECT magnitude FROM catalog_events
            WHERE magnitude IS NOT NULL
              AND latitude BETWEEN {CF_BBOX['lat_min']} AND {CF_BBOX['lat_max']}
              AND longitude BETWEEN {CF_BBOX['lon_min']} AND {CF_BBOX['lon_max']}
            """
        ).df()
        con.close()
        if not df.empty:
            return pd.Series(df["magnitude"].to_numpy(), name="magnitude")
        print("ATTENZIONE: catalog_events vuoto nel bbox: fallback al CSV")
    if catalog_csv is not None and Path(catalog_csv).exists():
        df = pd.read_csv(catalog_csv)
        if mag_col not in df.columns:
            raise SystemExit(
                f"Colonna magnitudo '{mag_col}' assente in {catalog_csv}"
            )
        return pd.Series(df[mag_col].dropna().to_numpy(), name="magnitude")
    raise SystemExit(
        "Nessuna sorgente dati: serve --db-path (o CSV del catalogo esistente)"
    )


def b_value_aml(magnitudes: np.ndarray, mc: float) -> Optional[float]:
    """b-value maximum likelihood (Aki 1965) su M >= Mc."""
    m = magnitudes[magnitudes >= mc]
    if m.size < 10:
        return None
    mean_m = float(np.mean(m))
    if mean_m - mc <= 0:
        return None
    return float(np.log10(np.e) / (mean_m - mc))


def b_value_least_squares(
    magnitudes: np.ndarray, mc: float, max_mag: float, n_bins: int = 20
) -> tuple[Optional[float], Optional[float], np.ndarray, np.ndarray]:
    """Fit lineare classico su frequenza cumulativa binnata."""
    m = magnitudes[(magnitudes >= mc) & (magnitudes <= max_mag)]
    if m.size < 10:
        return None, None, np.array([]), np.array([])
    bins = np.linspace(mc, max_mag, n_bins + 1)
    counts, edges = np.histogram(m, bins=bins)
    cum = np.cumsum(counts[::-1])[::-1]  # frequenza cumulativa N(M >= m_i)
    centers = 0.5 * (edges[:-1] + edges[1:])
    valid = cum > 0
    X, Y = centers[valid], np.log10(cum[valid])
    if X.size < 2:
        return None, None, centers, cum
    slope, intercept = np.polyfit(X, Y, 1)
    return float(-slope), float(intercept), centers, cum


def rolling_b_value(
    events: pd.DataFrame, window_days: int, mc: float
) -> pd.DataFrame:
    """Serie causale del b-value AML: per ogni evento usa SOLO i window_days
    giorni PRECEDENTI (finestra chiusa a destra, niente future leakage)."""
    events = events.sort_values("time").reset_index(drop=True)
    out = []
    for _, row in events.iterrows():
        t0 = row["time"] - pd.Timedelta(days=window_days)
        win = events[(events["time"] >= t0)
                     & (events["time"] < row["time"])
                     & (events["magnitude"] >= mc)]
        b = b_value_aml(win["magnitude"].to_numpy(), mc) if len(win) else np.nan
        out.append({"time": row["time"], "b_rolling": b, "n_events": len(win)})
    return pd.DataFrame(out)


def make_plot(
    magnitudes: np.ndarray,
    b_ls: Optional[float],
    intercept: Optional[float],
    centers: np.ndarray,
    cum: np.ndarray,
    mc: float,
    b_aml: Optional[float],
    rolling: pd.DataFrame,
    window_days: int,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    if centers.size:
        valid = cum > 0
        ax.semilogy(centers[valid], cum[valid], "o-", ms=4,
                    label="Frequenza cumulativa (binned)")
        if b_ls is not None and intercept is not None:
            x_fit = np.linspace(mc, float(centers.max()), 50)
            ax.semilogy(x_fit, 10 ** (intercept - b_ls * x_fit), "--",
                        label=f"fit LS: b = {b_ls:.3f}")
    ax.set_xlabel("Magnitudo M")
    ax.set_ylabel("Numero cumulativo di eventi (M >= m)")
    ax.set_title("Legge di Gutenberg-Richter (magnitudini reali INGV)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    if not rolling.empty:
        ax.plot(rolling["time"], rolling["b_rolling"], lw=0.9,
                color="C0", label=f"b AML rolling {window_days}g (Mc = {mc})")
        if b_aml is not None:
            ax.axhline(b_aml, color="C3", ls="--", lw=1,
                       label=f"b AML globale = {b_aml:.3f}")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("b-value")
    ax.set_title("b-value AML a finestra mobile causale")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="b-value Gutenberg-Richter dalle magnitudini reali del catalogo"
    )
    parser.add_argument("catalog_csv", type=Path, nargs="?", default=None,
                        help="CSV del catalogo (fallback se il DB non e' disponibile)")
    parser.add_argument("--db-path", type=Path,
                        default=Path("data/db/seismic_output.duckdb"),
                        help="DuckDB con catalog_events (fonte preferita)")
    parser.add_argument("--mag-col", default="magnitude",
                        help="Colonna magnitudo nel CSV di fallback")
    parser.add_argument("--min-mag", type=float, default=1.0,
                        help="Completezza Mc per il fit (default 1.0, Campi Flegrei)")
    parser.add_argument("--max-mag", type=float, default=5.5,
                        help="Magnitudo massima del fit (default 5.5)")
    parser.add_argument("--window-days", type=int, default=ROLLING_DEFAULT_DAYS,
                        help="Finestra causale del b-value rolling (giorni)")
    parser.add_argument("--output-file", type=Path, default=None,
                        help="Report testuale")
    parser.add_argument("--output-png", type=Path, default=None,
                        help="PNG Gutenberg-Richter + serie rolling")
    args = parser.parse_args()

    print("Calcolo b-value dalle magnitudini reali del catalogo INGV...")
    mags = load_magnitudes(args.db_path, args.catalog_csv, args.mag_col)
    magnitudes = mags.to_numpy(dtype=float)
    print(f"Eventi nel bbox Campi Flegrei: {magnitudes.size}")

    b_aml = b_value_aml(magnitudes, args.min_mag)
    b_ls, intercept, centers, cum = b_value_least_squares(
        magnitudes, args.min_mag, args.max_mag
    )

    # Serie rolling causale (per il pannello 2 del PNG)
    rolling = pd.DataFrame()
    if args.db_path is not None and Path(args.db_path).exists():
        import duckdb

        con = duckdb.connect(str(args.db_path), read_only=True)
        events = con.execute(
            f"""
            SELECT time, magnitude FROM catalog_events
            WHERE magnitude >= {args.min_mag}
              AND latitude BETWEEN {CF_BBOX['lat_min']} AND {CF_BBOX['lat_max']}
              AND longitude BETWEEN {CF_BBOX['lon_min']} AND {CF_BBOX['lon_max']}
            ORDER BY time
            """
        ).df()
        con.close()
        if not events.empty:
            rolling = rolling_b_value(events, args.window_days, args.min_mag)

    report_lines = [
        "Analisi Gutenberg-Richter (magnitudini reali catalogo INGV):",
        "-" * 40,
        f"   Eventi nel bbox Campi Flegrei: {magnitudes.size}",
        f"   Completezza Mc = {args.min_mag}, M_max fit = {args.max_mag}",
    ]
    if b_aml is not None:
        report_lines.append(f"   b-value AML (Aki 1965): {b_aml:.4f}")
    else:
        report_lines.append("   b-value AML: non stimabile (<10 eventi sopra Mc)")
    if b_ls is not None:
        report_lines.append(
            f"   b-value fit lineare (binned): {b_ls:.4f} (a = {intercept:.4f})"
        )
    if not rolling.empty and rolling["b_rolling"].notna().any():
        report_lines.append(
            f"   b-value rolling {args.window_days}g: ultima stima "
            f"{rolling['b_rolling'].iloc[-1]:.4f} "
            f"su {int(rolling['n_events'].iloc[-1])} eventi"
        )
    report_text = "\n".join(report_lines)
    print(report_text)

    if args.output_file:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(report_text, encoding="utf-8")
        print(f"Report salvato in: {args.output_file}")
    if args.output_png:
        make_plot(magnitudes, b_ls, intercept, centers, cum,
                  args.min_mag, b_aml, rolling, args.window_days, args.output_png)
        print(f"PNG salvato in: {args.output_png}")


if __name__ == "__main__":
    main()
