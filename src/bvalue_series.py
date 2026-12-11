"""Serie sperimentale del b-value rolling (Fase D3-A — feature engineering).

 produce, per ogni istante di previsione ``t`` su griglia oraria UTC, il
b-value stimato sugli eventi della finestra strettamente passata::

    W_t = [t - 24h, t)      ovvero      {e_i : t - 24h <= time_i < t}

Riusa l'ESTIMATORE rigoroso gia' collaudato di
``examples/mobile_devices/calculate_b_value.py`` (PR #55):
- ``detect_mag_resolution`` (dM auto-rilevata PER FINESTRA);
- ``estimate_mc_maxc`` (MAXC ricalcolato su OGNI finestra: richiede
  ``>= MAXC_MIN_EVENTS`` eventi; sotto soglia -> NULL, mai una stima
  artificiale);
- ``b_value_aml`` (AML di Aki + correzione Utsu dM/2, sigma_b = b/sqrt(n)).

DISTINZIONE FONDAMENTALE (revisione D3): l'algoritmo di stima e' gia'
validato; la sua NUOVA APPLICAZIONE TEMPORALE (finestre mobili, numerosita'
variabile, soglie minime) e' quella che questa PR implementa e che la
validazione storica D3-B dovra' verificare autonomamente.

PERIMETRO D3-A (vincoli della revisione):
- la feature RESTA RISERVATA nel contratto D1: NESSUNA modifica a
  src/ml_contract.py;
- NESSUNA modifica alla vista ML (ingest_runs_to_db.py), a predict_live.py,
  ai bundle, al selettore, alla baseline shadow;
- l'output e' un ARTEFATTO SPERIMENTALE (CSV), non una feature operativa.

Regole difendibili:
- finestre con eventi < MIN_EVENTS_FINESTRA -> NULL (soglia motivata dalla
  stabilita' di MAXC, NON tarata per massimizzare la copertura);
- nessuna imputazione: NULL dichiarati, MAI zero o valori arbitrari;
- indipendenza dall'ordine di acquisizione (ordinamento interno per
  (time, event_id));
- indipendenza da eventi futuri: la stima in t NON cambia se il catalogo
  riceve eventi con time >= t (proprieta' testata);
- UTC: catalogo e griglia trattati come UTC (contratto timestamp);
- duplicati: dedup per event_id; id DISCORDANTI = conflitto AUDITATO
  (entrambi esclusi, conteggiati in attrs e nel report di copertura),
  mai scarti silenziosi;
- timestamp: griglia obbligatoriamente tz-aware UTC; catalogo naive-UTC
  (convenzione DuckDB della pipeline) o tz-aware UTC.

NOTA prestazioni: la scansione e' lineare per finestra sul catalogo
ordinato; prima di ottimizzare (searchsorted indicizzato) si MISURA il
tempo sul catalogo reale 2025-2026 in D3-B, senza cambiare la definizione
statistica.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "examples" / "mobile_devices"))

from calculate_b_value import (  # noqa: E402
    b_value_aml,
    detect_mag_resolution,
    estimate_mc_maxc,
)

# Soglia della finestra: MINIMO per la stabilita' di MAXC (l'estimatore
# rifiuta gia' sotto 50 eventi: vedi estimate_mc_maxc). Scelta motivata
# statisticamente, NON per massimizzare la copertura delle finestre.
MAXC_MIN_EVENTS = 50
# Soglia minima per la stima AML dopo la selezione m >= Mc (consistente
# con MIN_EVENTS_DEFAULT = 30 dell'estimatore).
AML_MIN_EVENTS = 30

WINDOW_HOURS_DEFAULT = 24

STATUS_OK = "ok"
STATUS_NULL_LOW_COUNT = "null_low_count"
STATUS_NULL_NO_MC = "null_no_mc"
STATUS_NULL_NO_ESTIMATE = "null_no_estimate"
STATUS_NULL_CATALOG = "null_catalog"


@dataclass(frozen=True)
class BvalueSeriesConfig:
    window_hours: int = WINDOW_HOURS_DEFAULT
    maxc_min_events: int = MAXC_MIN_EVENTS
    aml_min_events: int = AML_MIN_EVENTS

    def __post_init__(self) -> None:
        if self.window_hours <= 0:
            raise ValueError("window_hours deve essere positivo")
        if self.maxc_min_events < self.aml_min_events:
            raise ValueError("maxc_min_events >= aml_min_events richiesto")


def _dedup_events(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Dedup con CONFLITTI AUDITATI, mai scarti silenziosi.

    - event_id IDENTICI con dati IDENTICI (time+magnitude): duplicato
      semplice -> viene tenuto UNO (nessun doppio contributo);
    - event_id IDENTICI con dati DISCORDANTI: CONFLITTO da auditare ->
      ENTRAMBI esclusi dalla stima (nessuna scelta automatica del primo,
      che nasconderebbe l'incongruenza) e conteggiati.
    - senza event_id: dedup per righe identiche (time+magnitude),
      dichiarato nel conteggio.
    """
    out = df.copy()
    n_conflitti = 0
    if "event_id" in out.columns:
        out = out.sort_values(["time", "event_id"])
        grp = out.groupby("event_id", dropna=False)
        n_conflitti = int(
            (grp["time"].nunique() > 1).sum()
            + (grp["magnitude"].nunique() > 1).sum()
        )
        # id discordanti: esclusi ENTRAMBI (audit); id concordi: uno solo

        def _keep(g: pd.DataFrame) -> pd.DataFrame:
            if g["time"].nunique() > 1 or g["magnitude"].nunique() > 1:
                return g.iloc[0:0]
            return g.iloc[[0]]
        out = grp.apply(_keep, include_groups=False).reset_index()
    else:
        cols = [c for c in ("time", "magnitude") if c in out.columns]
        if cols:
            out = out.drop_duplicates(subset=cols, keep="first")
    return out, n_conflitti


def compute_bvalue_rolling(
    catalog: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    config: BvalueSeriesConfig | None = None,
) -> pd.DataFrame:
    """Serie oraria sperimentale del b-value rolling.

    Args:
        catalog: eventi con colonne ``time`` (datetime) e ``magnitude``
            (numerica); opzionale ``event_id`` per la dedup. DEVE essere
            gia' filtrata sul bbox e gia' deduplicata a monte (sync Fase A):
            la dedup interna e' una difesa in profondita'.
        timestamps: griglia oraria UTC degli istanti di previsione ``t``.
        config: soglie della finestra.

    Returns:
        DataFrame con colonne ``timestamp`` (l'istante t), ``b_value``,
        ``sigma_b``, ``mc``, ``d_m``, ``n_events``, ``status``.
        ``b_value`` e' NULL (None) per finestre non stimabili: MAI zero,
        MAI imputato.
    """
    cfg = config or BvalueSeriesConfig()

    required = {"time", "magnitude"}
    missing = required - set(catalog.columns)
    if missing:
        raise ValueError(f"catalogo privo delle colonne {sorted(missing)}")

    # VALIDAZIONE TIMESTAMP esplicita (contratto UTC):
    # - griglia: DEVE essere tz-aware UTC (rifiutati naive e altre tz);
    # - catalogo: TIMESTAMP DuckDB e' naive-UTC per convenzione della
    #   pipeline (Fase A/C): accettato se naive, rifiutato se tz != UTC
    times_grid = pd.DatetimeIndex(timestamps)
    if times_grid.tz is None:
        raise ValueError(
            "la griglia dei timestamp deve essere tz-aware UTC (naive non "
            "ammessi: ambiguita' sui confini della finestra)"
        )
    if str(times_grid.tz) != "UTC":
        raise ValueError(f"la griglia deve essere UTC, trovato {times_grid.tz}")
    cat_tz = pd.to_datetime(catalog["time"]).dt.tz
    if cat_tz is not None and str(cat_tz) != "UTC":
        raise ValueError(f"catalogo non UTC: {cat_tz}")

    events, n_conflitti = _dedup_events(catalog)
    # ordinamento deterministico: risultato indipendente dall'ordine
    # di acquisizione
    if "event_id" in events.columns:
        events = events.sort_values(["time", "event_id"])
    else:
        events = events.sort_values(["time"])
    # normalizzazione interna a naive-UTC DOPO la validazione esplicita:
    # confronti omogenei sia con TIMESTAMP DuckDB (naive-UTC) sia con
    # griglie tz-aware (duckdb restituisce datetime64[us])
    times = pd.to_datetime(events["time"])
    if getattr(times.dtype, "tz", None) is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    times = times.to_numpy()
    mags = pd.to_numeric(events["magnitude"], errors="coerce").to_numpy()

    rows = []
    for t in timestamps:
        t_ts = pd.Timestamp(t)
        if t_ts.tz is not None:
            t_ts = t_ts.tz_convert("UTC").tz_localize(None)
        t_np = t_ts.to_datetime64()
        lo = t_np - np.timedelta64(cfg.window_hours, "h")
        # finestra [t-24h, t): INCLUSO il limite inferiore, ESCLUSO t
        mask = (times >= lo) & (times < t_np)
        m_window = mags[mask]
        m = m_window[np.isfinite(m_window)]
        n_events = int(m.size)

        if n_events < cfg.maxc_min_events:
            rows.append(
                {"timestamp": t, "b_value": None, "sigma_b": None,
                 "mc": None, "d_m": None, "n_events": n_events,
                 "status": STATUS_NULL_LOW_COUNT}
            )
            continue
        d_m = detect_mag_resolution(m)
        mc = estimate_mc_maxc(m, d_m)
        if mc is None:
            rows.append(
                {"timestamp": t, "b_value": None, "sigma_b": None,
                 "mc": None, "d_m": float(d_m), "n_events": n_events,
                 "status": STATUS_NULL_NO_MC}
            )
            continue
        est = b_value_aml(
            m, mc, d_m, min_events=cfg.aml_min_events
        )
        if est is None:
            rows.append(
                {"timestamp": t, "b_value": None, "sigma_b": None,
                 "mc": float(mc), "d_m": float(d_m), "n_events": n_events,
                 "status": STATUS_NULL_NO_ESTIMATE}
            )
            continue
        b, sigma = est
        rows.append(
            {"timestamp": t, "b_value": float(b), "sigma_b": float(sigma),
             "mc": float(mc), "d_m": float(d_m), "n_events": n_events,
             "status": STATUS_OK}
        )
    series = pd.DataFrame(rows)
    series.attrs["n_conflitti_event_id"] = n_conflitti
    return series


def series_coverage_report(series: pd.DataFrame) -> dict:
    """Sintesi della copertura della serie sperimentale (per D3-B)."""
    total = len(series)
    by_status = series["status"].value_counts().to_dict()
    ok = int(by_status.get(STATUS_OK, 0))
    null_mai_imputati = bool(
        # DERIVATO dai dati: ogni b NULL ha uno status NULL_* esplicito e
        # ogni b valorizzato ha status ok — nessuno zero arbitrario
        series.loc[series["b_value"].isna(), "status"].str.startswith("null").all()
        and series.loc[series["b_value"].notna(), "status"].eq(STATUS_OK).all()
    )
    return {
        "finestre_totali": total,
        "finestre_stimate": ok,
        "pct_valutate": round(100.0 * ok / total, 2) if total else 0.0,
        "stati": by_status,
        "n_conflitti_event_id": int(
            series.attrs.get("n_conflitti_event_id", 0)
        ),
        "null_mai_imputati": null_mai_imputati,
    }
