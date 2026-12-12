#!/usr/bin/env python3
"""b-value Gutenberg-Richter dai magnitudini REALI del catalogo INGV.

Pipeline di calcolo (rev. tecnica PR #55, tutte le fasi auditabili):

1. SELEZIONE DATI: catalog_events dal DuckDB con il bbox CANONICO di
   sync_ingv_catalog.resolve_bbox() (dinamico dalle stazioni C* con margine
   0.15 gradi, NON un rettangolo fisso). Audit di mag_type/event_type,
   esclusione di magnitudini non finite o fuori intervallo fisico.
2. COMPLETEZZA (Mc): stimata con MAXC (Maximum Curvature) per default
   (--mc-method auto); --min-mag rimane disponibile come override
   ESPERIMENTALE ma il valore non e' piu' presentato come validato.
   Report di sensibilita': b stimato a Mc-0.2 / Mc / Mc+0.2.
3. MOTORE STATISTICO: AML di Aki (1965) con correzione per la
   discretizzazione delle magnitudini (Utsu): b = log10(e) / (<M> - (Mc - dM/2))
   con dM = risoluzione delle magnitudini (auto-rilevata o --d-mag).
   Incertezza: sigma_b ~ b/sqrt(n) (delta method), IC 95%.
   Il fit LS binnato resta SOLO descrittivo/grafico (conteggi cumulativi
   correlati, nessuna gestione dell'incertezza: dichiarato nel report).
4. ANALISI TEMPORALE: rolling causale O(n) (due indici con searchsorted,
   finestra chiusa a destra), minimo di eventi configurabile (--min-events),
   banda IC 95% nel PNG.
5. AUDIT: report con provenienza, parametri, conteggi di qualita' e
   distribuzione mag_type/event_type.

Uso:
    python examples/mobile_devices/calculate_b_value.py \
        --db-path data/db/seismic_output.duckdb \
        --output-file b_value_report.txt --output-png b_value.png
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

# Fallback del bbox (identico a sync_ingv_catalog: usato SOLO da resolve_bbox)
DEFAULT_BBOX = {"lat_min": 40.628, "lat_max": 41.035,
                "lon_min": 13.903, "lon_max": 14.347}

ROLLING_DEFAULT_DAYS = 7
MIN_EVENTS_DEFAULT = 30
MAG_PHYS_MIN = 0.0
MAG_PHYS_MAX = 9.5


def resolve_bbox(db_path: Optional[Path]) -> dict[str, float]:
    """Bbox CANONICO: riusa la regola di sync_ingv_catalog (stazioni C* +0.15,
    fallback hardcoded). Una sola implementazione della regola geografica."""
    if db_path is not None and Path(db_path).exists():
        try:
            from scripts.sync_ingv_catalog import resolve_bbox as _resolve

            return _resolve(Path(db_path))
        except Exception:  # noqa: BLE001 - fallback se il DB non e' apribile
            pass
    return dict(DEFAULT_BBOX)


def load_catalog(
    db_path: Optional[Path], catalog_csv: Optional[Path], mag_col: str
) -> tuple[pd.DataFrame, str]:
    """Catalogo (event_id, time, magnitude, mag_type, event_type) dal DuckDB
    o CSV. event_id e' incluso per la deduplicazione a valle (serie rolling
    D3-A); nel ramo CSV, se assente, viene sintetizzato progressivo.

    Returns:
        (df, provenienza) — la provenienza finisce nel report di audit.
    """
    if db_path is not None and Path(db_path).exists():
        import duckdb

        bbox = resolve_bbox(db_path)
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            df = con.execute(
                f"""
                SELECT event_id, time, magnitude, mag_type, event_type FROM catalog_events
                WHERE magnitude IS NOT NULL
                  AND latitude BETWEEN {bbox['lat_min']} AND {bbox['lat_max']}
                  AND longitude BETWEEN {bbox['lon_min']} AND {bbox['lon_max']}
                """
            ).df()
        except Exception as exc:  # noqa: BLE001
            print(f"ATTENZIONE: catalog_events non leggibile ({exc}): fallback CSV")
            df = pd.DataFrame()
        finally:
            con.close()
        if not df.empty:
            return df, f"duckdb:{Path(db_path)} bbox={bbox}"
        print("ATTENZIONE: catalog_events vuoto nel bbox: fallback CSV")
    if catalog_csv is not None and Path(catalog_csv).exists():
        df = pd.read_csv(catalog_csv)
        if mag_col not in df.columns:
            raise SystemExit(
                f"Colonna magnitudo '{mag_col}' assente in {catalog_csv}: "
                "il CSV dei delta NON e' un catalogo di magnitudini"
            )
        # GUARDIA BBOX anche sul ramo CSV (audit 2026-12-11, P0 qualita' dati):
        # senza coordinate NON si puo' verificare il filtro spaziale -> il CSV
        # e' RIFIUTATO (fallimento esplicito, mai un bypass silenzioso).
        # Stessa regola del ramo DB: bbox canonico, coordinate mancanti/non
        # verificabili escluse (semantica SQL BETWEEN: NULL -> fuori).
        missing_geo = {"latitude", "longitude"} - set(df.columns)
        if missing_geo:
            raise SystemExit(
                f"CSV catalogo {catalog_csv} privo delle colonne "
                f"{sorted(missing_geo)}: impossibile applicare il filtro "
                "spaziale bbox Campi Flegrei (nessun bypass del bbox)"
            )
        bbox = resolve_bbox(None)  # senza DB: DEFAULT_BBOX canonico
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        in_bbox = (
            lat.between(bbox["lat_min"], bbox["lat_max"])
            & lon.between(bbox["lon_min"], bbox["lon_max"])
        )
        n_esclusi = int((~in_bbox).sum())
        if n_esclusi:
            df = df[in_bbox].copy()
        if "event_id" not in df.columns:
            df["event_id"] = [f"csv_{i}" for i in range(len(df))]
        df["time"] = pd.to_datetime(
            df.get("time", pd.Series(pd.NaT, index=df.index)), errors="coerce"
        )
        for col in ("mag_type", "event_type"):
            if col not in df.columns:
                df[col] = None
        return df, (
            f"csv:{Path(catalog_csv)} bbox={bbox} "
            f"esclusi_fuori_bbox={n_esclusi}"
        )
    raise SystemExit(
        "Nessuna sorgente dati valida: serve --db-path con catalog_events "
        "popolato, o un CSV del CATALOGO (non dei delta)"
    )


def quality_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Esclusioni contate per causa: magnitudini non finite/fuori range."""
    audit = {"n_totale": len(df)}
    m = pd.to_numeric(df["magnitude"], errors="coerce")
    bad_nonfinite = int((~np.isfinite(m.to_numpy(dtype=float))).sum())
    audit["n_non_finiti"] = bad_nonfinite
    df = df[np.isfinite(m.to_numpy(dtype=float))].copy()
    df["magnitude"] = m[np.isfinite(m)]
    in_range = (df["magnitude"] >= MAG_PHYS_MIN) & (df["magnitude"] <= MAG_PHYS_MAX)
    audit["n_fuori_range_fisico"] = int((~in_range).sum())
    df = df[in_range].reset_index(drop=True)
    audit["n_usati"] = len(df)
    return df, audit


def detect_mag_resolution(magnitudes: np.ndarray) -> float:
    """Risoluzione dM delle magnitudini catalogate (auto-rilevata).

    dM = minima differenza positiva tra i valori unici ordinati (snap a 1e-3
    per tollerare i float). La correzione Utsu usa (Mc - dM/2) al denominatore.
    """
    uniq = np.unique(np.round(magnitudes, 3))
    if uniq.size < 2:
        return 0.1
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 1e-6]
    if diffs.size == 0:
        return 0.1
    return float(np.round(diffs.min(), 3))


def estimate_mc_maxc(magnitudes: np.ndarray, d_m: float) -> Optional[float]:
    """Magnitudo di completezza con MAXC (Maximum Curvature).

    Il bin con la massima frequenza non cumulativa approssima Mc
    (Woessner & Wiemer 2005). Ritorna None se i dati sono insufficienti.
    """
    if magnitudes.size < 50:
        return None
    lo = float(np.floor(magnitudes.min() / d_m) * d_m) if d_m > 0 else magnitudes.min()
    hi = magnitudes.max() + d_m
    bins = np.arange(lo, hi + d_m, d_m)
    counts, edges = np.histogram(magnitudes, bins=bins)
    if counts.size == 0:
        return None
    i_max = int(np.argmax(counts))
    # Bordo INFERIORE del bin di massima frequenza, allineato alla griglia
    # delle magnitudini registrate: la selezione successiva (m registrati >= Mc)
    # deve includere l'intero bin di Mc, altrimenti la correzione Utsu dM/2
    # scambia la coda (verifica numerica: col centro del bin il campione
    # perdeva il bin completo di Mc e b sottostimava del 10%)
    return float(edges[i_max])


def b_value_aml(
    magnitudes: np.ndarray, mc: float, d_m: float,
    min_events: int = MIN_EVENTS_DEFAULT,
) -> Optional[tuple[float, float]]:
    """AML di Aki con correzione Utsu per magnitudini discretizzate.

    b = log10(e) / (<M> - (Mc - dM/2)); ritorna (b, sigma_b) con
    sigma_b ~ b/sqrt(n) (delta method, Shi & Bolt), o None se n < min_events.
    """
    m = magnitudes[magnitudes >= mc]
    if m.size < min_events:
        return None
    mean_m = float(np.mean(m))
    denom = mean_m - (mc - d_m / 2.0)
    if denom <= 0:
        return None
    b = float(np.log10(np.e) / denom)
    sigma = float(b / np.sqrt(m.size))
    return b, sigma


def b_value_least_squares(
    magnitudes: np.ndarray, mc: float, max_mag: float, d_m: float,
    n_bins: int = 20,
) -> tuple[Optional[float], Optional[float], np.ndarray, np.ndarray]:
    """Fit lineare descrittivo su frequenza cumulativa binnata.

    LIMITI DICHIARATI: bin a numero fisso, conteggi cumulativi correlati,
    nessuna incertezza sui conteggi. Servire SOLO per il grafico: NON e' una
    stima statistica equivalente all'AML.
    """
    m = magnitudes[(magnitudes >= mc) & (magnitudes <= max_mag)]
    if m.size < 10:
        return None, None, np.array([]), np.array([])
    bins = np.linspace(mc, max_mag, n_bins + 1)
    counts, edges = np.histogram(m, bins=bins)
    cum = np.cumsum(counts[::-1])[::-1]
    centers = 0.5 * (edges[:-1] + edges[1:])
    valid = cum > 0
    X, Y = centers[valid], np.log10(cum[valid])
    if X.size < 2:
        return None, None, centers, cum
    slope, intercept = np.polyfit(X, Y, 1)
    return float(-slope), float(intercept), centers, cum


def rolling_b_value(
    events: pd.DataFrame, window_days: int, mc: float, d_m: float,
    min_events: int = MIN_EVENTS_DEFAULT,
) -> pd.DataFrame:
    """Serie causale del b-value AML (O(n) con searchsorted).

    Per ogni evento la finestra [t - window_days, t) contiene SOLO eventi
    precedenti (chiusa a destra: niente future leakage). Finestre con meno
    di min_events eventi restano NaN (numerosita' insufficiente).
    """
    events = events.sort_values("time").reset_index(drop=True)
    t = pd.to_datetime(events["time"]).to_numpy()
    mags = events["magnitude"].to_numpy(dtype=float)

    left = np.searchsorted(t, t - np.timedelta64(window_days, "D"), side="left")
    # Finestra [t-window, t): l'estremo destro e' l'indice i (eventi coevi
    # esclusi per costruzione, senza searchsorted right su t).

    rows = []
    for i in range(len(t)):
        m_win = mags[left[i]:i]  # eventi in [t-window, t)
        m_win = m_win[m_win >= mc]
        n = int(m_win.size)
        est = b_value_aml(m_win, mc, d_m, min_events) if n else None
        rows.append({
            "time": t[i],
            "b_rolling": float(est[0]) if est else np.nan,
            "b_sigma": float(est[1]) if est else np.nan,
            "n_events": n,
        })
    return pd.DataFrame(rows)


def sensitivity_report(magnitudes: np.ndarray, mc: float, d_m: float,
                       min_events: int) -> list[str]:
    """Sensibilita' della stima AML a Mc +- 0.2 (paragrafo 3 del report)."""
    lines = ["   Sensibilita' a Mc (AML):"]
    for mc_i in (mc - 0.2, mc, mc + 0.2):
        est = b_value_aml(magnitudes, mc_i, d_m, min_events)
        val = f"b = {est[0]:.4f} +/- {est[1]:.4f}" if est else "n. eventi insufficienti"
        label = "Mc" if abs(mc_i - mc) < 1e-9 else ("Mc-0.2" if mc_i < mc else "Mc+0.2")
        lines.append(f"      {label:>5} = {mc_i:.2f}: {val}")
    return lines


def make_plot(
    magnitudes: np.ndarray, b_ls: Optional[float], intercept: Optional[float],
    centers: np.ndarray, cum: np.ndarray, mc: float,
    b_aml: Optional[float], sigma_aml: Optional[float],
    rolling: pd.DataFrame, window_days: int, min_events: int, out_png: Path,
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
                        label=f"fit LS (solo descrittivo): b = {b_ls:.3f}")
    if b_aml is not None:
        ax.axvline(mc, color="C3", ls=":", lw=1.2, label=f"Mc (MAXC) = {mc:.2f}")
    ax.set_xlabel("Magnitudo M")
    ax.set_ylabel("Numero cumulativo di eventi (M >= m)")
    ax.set_title("Legge di Gutenberg-Richter (magnitudini reali INGV)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    if not rolling.empty:
        r = rolling.dropna(subset=["b_rolling"])
        low_n = rolling[rolling["b_rolling"].isna()]
        ax.plot(r["time"], r["b_rolling"], lw=0.9, color="C0",
                label=f"b AML rolling {window_days}g (min {min_events} ev.)")
        # Banda IC 95%: l'incertezza deve essere visibile, non solo il valore
        lo = (r["b_rolling"] - 1.96 * r["b_sigma"]).to_numpy()
        hi = (r["b_rolling"] + 1.96 * r["b_sigma"]).to_numpy()
        ax.fill_between(r["time"], lo, hi, alpha=0.25, color="C0",
                        label="IC 95% (sigma ~ b/sqrt(n))")
        if len(low_n):
            ax.plot(low_n["time"], [ax.get_ylim()[0]] * len(low_n), "|",
                    color="gray", ms=4, alpha=0.4)
        if b_aml is not None and sigma_aml is not None:
            ax.axhline(b_aml, color="C3", ls="--", lw=1,
                       label=f"b AML = {b_aml:.3f} +/- {sigma_aml:.3f}")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("b-value")
    ax.set_title("b-value AML a finestra mobile causale")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="b-value Gutenberg-Richter (AML Aki + correzione Utsu, Mc MAXC)"
    )
    parser.add_argument("catalog_csv", type=Path, nargs="?", default=None,
                        help="CSV del CATALOGO eventi (fallback; NON i delta)")
    parser.add_argument("--db-path", type=Path,
                        default=Path("data/db/seismic_output.duckdb"),
                        help="DuckDB con catalog_events (fonte preferita)")
    parser.add_argument("--mag-col", default="magnitude",
                        help="Colonna magnitudo nel CSV di fallback")
    parser.add_argument("--mc-method", choices=("auto", "fixed"), default="auto",
                        help="Mc da MAXC (auto, default) o fisso con --min-mag")
    parser.add_argument("--min-mag", type=float, default=None,
                        help="Mc ESPLICITA (solo con --mc-method fixed; "
                             "sperimentale: preferire l'auto-stima MAXC)")
    parser.add_argument("--max-mag", type=float, default=5.5,
                        help="Magnitudo massima del fit LS descrittivo")
    parser.add_argument("--d-mag", type=float, default=None,
                        help="Risoluzione magnitudini (default: auto-rilevata)")
    parser.add_argument("--window-days", type=int, default=ROLLING_DEFAULT_DAYS,
                        help="Finestra causale del b-value rolling (giorni)")
    parser.add_argument("--min-events", type=int, default=MIN_EVENTS_DEFAULT,
                        help="Numero minimo di eventi per una stima (default 30)")
    parser.add_argument("--output-file", type=Path, default=None)
    parser.add_argument("--output-png", type=Path, default=None)
    args = parser.parse_args()

    # --- 1. Selezione dati + audit di qualita'
    df, provenance = load_catalog(args.db_path, args.catalog_csv, args.mag_col)
    df, audit = quality_audit(df)
    magnitudes = df["magnitude"].to_numpy(dtype=float)
    print(f"Eventi usati: {audit['n_usati']}/{audit['n_totale']} "
          f"(esclusi: {audit['n_non_finiti']} non finiti, "
          f"{audit['n_fuori_range_fisico']} fuori range fisico)")

    # --- 2. Completezza Mc + risoluzione dM
    d_m = args.d_mag if args.d_mag else detect_mag_resolution(magnitudes)
    if args.mc_method == "fixed" and args.min_mag is not None:
        mc = float(args.min_mag)
        mc_note = "fornita esplicitamente (sperimentale)"
    else:
        mc = estimate_mc_maxc(magnitudes, d_m)
        if mc is None:
            raise SystemExit(
                "Impossibile stimare Mc con MAXC (<50 eventi): fornire "
                "--mc-method fixed --min-mag <Mc> esplicita"
            )
        mc_note = "stimata con MAXC (Woessner & Wiemer 2005)"

    # --- 3. Motore statistico
    est = b_value_aml(magnitudes, mc, d_m, args.min_events)
    b_aml, sigma_aml = (est if est else (None, None))
    b_ls, intercept, centers, cum = b_value_least_squares(
        magnitudes, mc, args.max_mag, d_m
    )

    # --- 4. Analisi temporale (rolling causale O(n))
    rolling = pd.DataFrame()
    if "time" in df.columns and df["time"].notna().any():
        rolling = rolling_b_value(
            df[["time", "magnitude"]], args.window_days, mc, d_m, args.min_events
        )

    # --- 5. Report di audit
    L = [
        "Analisi Gutenberg-Richter (magnitudini reali catalogo INGV):",
        "-" * 60,
        f"   Provenienza: {provenance}",
        f"   Parametri: Mc={mc:.2f} ({mc_note}), dM={d_m:.3f}, "
        f"finestra rolling={args.window_days}g, min eventi={args.min_events}",
        f"   Qualita' catalogo: usati {audit['n_usati']}/{audit['n_totale']}"
        f" (non finiti: {audit['n_non_finiti']}, fuori range: "
        f"{audit['n_fuori_range_fisico']})",
    ]
    for col, name in (("mag_type", "mag_type"), ("event_type", "event_type")):
        if col in df.columns and df[col].notna().any():
            dist = df[col].value_counts().to_dict()
            L.append(f"   Audit {name}: {dist}")
            if len(dist) > 1:
                L.append(
                    f"   ATTENZIONE: {name} eterogeneo — verificare la "
                    "compatibilita' della popolazione sismica"
                )
    if b_aml is not None:
        L.append(f"   b-value AML (Aki 1965, corr. Utsu dM/2): {b_aml:.4f}")
        L.append(f"      sigma_b ~ b/sqrt(n): {sigma_aml:.4f}")
        L.append(f"      IC 95%: [{b_aml - 1.96 * sigma_aml:.4f}, "
                 f"{b_aml + 1.96 * sigma_aml:.4f}] su n={int((magnitudes >= mc).sum())}")
    else:
        L.append("   b-value AML: non stimabile (eventi sopra Mc < min-events)")
    L.extend(sensitivity_report(magnitudes, mc, d_m, args.min_events))
    if b_ls is not None:
        L.append(f"   fit LS binnato (SOLO descrittivo, vedi limiti): "
                 f"{b_ls:.4f} (a = {intercept:.4f})")
    if not rolling.empty and rolling["b_rolling"].notna().any():
        last_ok = rolling.dropna(subset=["b_rolling"]).iloc[-1]
        L.append(f"   b-value rolling {args.window_days}g: ultima stima "
                 f"{last_ok['b_rolling']:.4f} +/- {last_ok['b_sigma']:.4f} "
                 f"su {int(last_ok['n_events'])} eventi")
    report_text = "\n".join(L)
    print(report_text)

    if args.output_file:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(report_text, encoding="utf-8")
        print(f"Report salvato in: {args.output_file}")
    if args.output_png:
        make_plot(magnitudes, b_ls, intercept, centers, cum, mc,
                  b_aml, sigma_aml, rolling, args.window_days,
                  args.min_events, args.output_png)
        print(f"PNG salvato in: {args.output_png}")


if __name__ == "__main__":
    main()
