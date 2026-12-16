"""Contratto ML unificato della pipeline (Fase D1).

Fonte dichiarativa UNICA per:

- **Timing**: istante di previsione, finestre delle feature, semantica del
  target, gestione dei valori mancanti (in linea con la Fase C / PR #57).
- **Schema delle feature**: colonne e ordine canonico esposti da
  ``ml_features_ready_view`` (``ingest_runs_to_db.py``).
- **Bundle di inferenza**: chiavi obbligatorie/opzionali del ``.pkl``
  prodotto da ``scripts/train_risk_model.py`` e consumato da
  ``scripts/predict_risk.py``.

Questa e' la Fase D1: SOLO contratto + validazione. Nessuno script di
training/inferenza/monitoring viene modificato qui; l'adozione avviene in
D2 (inferenza live) e D3 (retraining) con verifica di equivalenza.

Documento di riferimento: ``docs/CONTRATTO_ML.md``.
La corrispondenza documento <-> contratto e' imposta da
``tests/test_ml_contract.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import pandas as pd

CONTRACT_VERSION = "1.0.0-fase-d1"

# ---------------------------------------------------------------------------
# 1. CONTRATTO TEMPORALE (allineato alla Fase C, PR #57)
# ---------------------------------------------------------------------------

PREDICTION_INSTANT = "inizio dell'ora t (t NON osservabile: e' in corso)"
FEATURE_WINDOW_SQL = "ROWS BETWEEN {n} PRECEDING AND 1 PRECEDING"
FEATURE_WINDOWS_H = (6, 12, 24, 48)
INSTANTANEOUS_SEMANTICS = "LAG(x) OVER (ORDER BY timestamp): valore dell'ora t-1 (chiusa)"
TARGET_COLUMN = "Target_Allarme"
TARGET_HORIZON_HOURS = 6
TARGET_SEMANTICS = "esiste evento con e.time > t AND e.time <= t + 6h"
TARGET_EXCLUSION = "timestamp < max(arrival_iso) - INTERVAL '6' HOUR (righe senza orizzonte)"
IMPUTATION_POLICY = "ffill() per-feature in ordine temporale, poi fillna(0)"
TIMESTAMP_COLUMN = "timestamp"
TIMESTAMP_CONTRACT = "UTC, griglia oraria continua date_trunc('hour', ...), ordinata"

# ---------------------------------------------------------------------------
# 2. SCHEMA DELLE FEATURE (ml_features_ready_view, ingest_runs_to_db.py)
# ---------------------------------------------------------------------------
# kind:
#   counter   = conteggi di trigger/eventi (>= 0)
#   statistic = statistiche di segnale/energia (float)
#   flag      = binarie 0/1
#   calendar  = derivate dal calendario dell'ora t
#   reserved  = presenti per compatibilita', NON alimentate (vedi nota)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str
    window_h: int | None = None      # None = istantanea (LAG 1h) o calendario
    note: str = ""


def _counter(name: str, window: int | None) -> FeatureSpec:
    return FeatureSpec(name, "counter", window)


def _stat(name: str, window: int | None) -> FeatureSpec:
    return FeatureSpec(name, "statistic", window)


def _flag(name: str, note: str = "") -> FeatureSpec:
    return FeatureSpec(name, "flag", None, note)


def _calendar(name: str) -> FeatureSpec:
    return FeatureSpec(name, "calendar", None)


FEATURE_SCHEMA: tuple[FeatureSpec, ...] = (
    # ORDINE CANONICO = ordine della proiezione REALE di ml_features_ready_view
    # (ramo finale della UNION in ingest_runs_to_db.py): train_risk_model prende
    # le colonne della vista in quest'ordine, quindi e' l'ordine di feature_names
    # nei bundle. Il test test_schema_combacia_con_la_vista_sql_effettiva lo
    # impone in ENTRAMBE le direzioni (insieme E sequenza).
    # --- istantanee (LAG 1h: ora t-1) ---
    _counter("numero_eventi", None),
    _stat("energia_max", None),
    _stat("energia_media", None),
    _stat("energia_std", None),
    # --- finestre mobili strettamente passate [t-N, t-1] ---
    _counter("eventi_ultime_6h", 6),
    _stat("energia_max_ultime_6h", 6),
    _stat("energia_media_ultime_6h", 6),
    _counter("eventi_ultime_12h", 12),
    _stat("energia_max_ultime_12h", 12),
    _stat("energia_media_ultime_12h", 12),
    _counter("eventi_ultime_24h", 24),
    _stat("energia_max_ultime_24h", 24),
    _stat("energia_media_ultime_24h", 24),
    _counter("eventi_ultime_48h", 48),
    _stat("energia_max_ultime_48h", 48),
    _stat("energia_media_ultime_48h", 48),
    # --- calendario dell'ora t ---
    _calendar("ora_del_giorno"),
    _calendar("giorno_della_settimana"),
    _flag("is_notte"),
    _flag("is_weekend"),
    # --- riservata: NON alimentata (sempre NULL nella vista) ---
    FeatureSpec(
        "bvalue_rolling_24h", "reserved", 24,
        "sempre NULL nella vista: NON usare nei modelli finche' non verra' "
        "alimentata e validata (backlog separato)",
    ),
    # --- completezza telemetria ---
    _flag("is_data_complete", "1 se >=95% delle stazioni attese ha trasmesso (LAG 1h)"),
    # --- feature energetiche causali (RSAM, PR #49) ---
    _stat("net_rms_log_ratio_med", None),
    _stat("net_peak_log_ratio_med", None),
    _counter("n_stations_energy", None),
    _stat("frac_stations_2x_rms", None),
    _stat("net_rms_log_ratio_6h", 6),
    _stat("net_rms_log_ratio_max_24h", 24),
    _stat("frac_stations_2x_6h", 6),
    _stat("frac_stations_2x_max_24h", 24),
    # --- catalogo (finestra strettamente passata) ---
    _counter("eventi_catalogo_6h", 6),
    _stat("magnitudo_max_6h", 6),
    # --- target continuo issue #81: conteggio eventi M>=1.5 in [t-24h, t] ---
    _counter("event_count_24h", 24),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURE_SCHEMA)
# Solo le feature AMMESSE ai modelli: le 'reserved' NON sono utilizzabili
# (sempre NULL nella vista) e il contratto le RIFIUTA nei bundle.
MODEL_FEATURE_NAMES: tuple[str, ...] = tuple(
    f.name for f in FEATURE_SCHEMA if f.kind != "reserved"
)
RESERVED_FEATURE_NAMES: tuple[str, ...] = tuple(
    f.name for f in FEATURE_SCHEMA if f.kind == "reserved"
)
assert set(MODEL_FEATURE_NAMES) | set(RESERVED_FEATURE_NAMES) == set(FEATURE_NAMES)

# Colonne NON-feature presenti nella vista
ID_COLUMNS: tuple[str, ...] = ("timestamp", "source")
TARGET_COLUMNS: tuple[str, ...] = ("Target_Allarme",)

# ---------------------------------------------------------------------------
# 3. CONTRATTO DEL BUNDLE DI INFERENZA (.pkl di train_risk_model.py)
# ---------------------------------------------------------------------------

BUNDLE_REQUIRED_KEYS: tuple[str, ...] = (
    "contract_version",  # versione del contratto ML con cui e' stato addestrato
    "model_type", "model", "feature_names", "threshold",
)
BUNDLE_OPTIONAL_KEYS: tuple[str, ...] = (
    "scaler",            # StandardScaler fit SOLO su sub-train 85% (PR #49)
    "lookback",           # finestre 3D del Transformer (int o None)
    "optimal_threshold",  # alias storico di threshold (metadata Transformer)
    "training_timestamp",
    "dataset_max_ts",    # data di validita' geotodica del training set
)
BUNDLE_MODEL_TYPES: tuple[str, ...] = ("xgboost", "random_forest", "transformer")


@dataclass
class ContractReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. VALIDAZIONI
# ---------------------------------------------------------------------------


def validate_bundle(bundle: Mapping[str, Any]) -> ContractReport:
    """Valida il bundle .pkl contro il contratto D1."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(bundle, Mapping):
        return ContractReport(False, errors=["il bundle non e' un Mapping (dict)"])

    for key in BUNDLE_REQUIRED_KEYS:
        if key not in bundle:
            if key == "contract_version":
                errors.append(
                    "bundle LEGACY senza 'contract_version': bundle prodotto "
                    "prima del contratto D1; NON e' automaticamente conforme. "
                    "Rigenerare il bundle dal training (D3) o, in transizione "
                    "D2, gestirlo esplicitamente come non certificato"
                )
            else:
                errors.append(f"chiave obbligatoria mancante: '{key}'")

    cv = bundle.get("contract_version")
    if cv is not None and str(cv) != CONTRACT_VERSION:
        errors.append(
            f"contract_version '{cv}' incompatibile con il contratto corrente "
            f"'{CONTRACT_VERSION}'"
        )

    if "model" in bundle and bundle["model"] is None:
        errors.append("'model' e' None")

    mt = bundle.get("model_type")
    if mt is not None and str(mt).lower() not in BUNDLE_MODEL_TYPES:
        errors.append(
            f"model_type '{mt}' non ammesso. Ammessi: {list(BUNDLE_MODEL_TYPES)}"
        )

    thr = bundle.get("threshold")
    if thr is not None:
        try:
            t = float(thr)
            if not 0.0 <= t <= 1.0:
                errors.append(f"threshold fuori range [0,1]: {t}")
        except (TypeError, ValueError):
            errors.append(f"threshold non numerica: {thr!r}")

    fn = bundle.get("feature_names")
    if fn is not None:
        if not isinstance(fn, (list, tuple)) or len(fn) == 0:
            errors.append("feature_names deve essere una lista non vuota")
        else:
            unknown = [c for c in fn if c not in FEATURE_NAMES]
            if unknown:
                errors.append(
                    f"feature fuori contratto (non presenti nella vista ML): {unknown}"
                )
            reserved = [c for c in fn if c in RESERVED_FEATURE_NAMES]
            if reserved:
                errors.append(
                    f"feature RISERVATE non utilizzabili nei modelli: {reserved}"
                )
            if len(set(fn)) != len(fn):
                errors.append("feature_names contiene duplicati")

    if "lookback" in bundle and bundle["lookback"] is not None:
        lb = bundle["lookback"]
        if not isinstance(lb, int) or lb <= 0:
            errors.append(f"lookback deve essere un intero positivo o None: {lb!r}")

    scaler = bundle.get("scaler")
    if scaler is not None and not hasattr(scaler, "transform"):
        errors.append("lo scaler deve esporre .transform() (o essere None: nessuno scaling)")

    if "dataset_max_ts" not in bundle:
        warnings.append(
            "dataset_max_ts assente: la data di validita' geotodica del "
            "training non e' dichiarata nel bundle (raccomandato)"
        )
    if "training_timestamp" not in bundle:
        warnings.append("training_timestamp assente (raccomandato)")

    return ContractReport(not errors, errors, warnings)


def validate_feature_frame(
    df: pd.DataFrame, stage: str = "pre"
) -> ContractReport:
    """Valida un frame di feature (riga della vista ML) contro il contratto.

    Controlli: colonna timestamp tz-aware UTC, griglia oraria monotona, senza
    duplicati e senza gap di 1h, presenza delle feature AMMESSE, riservate
    NULL, target binario.

    stage:
      - 'pre'  (default): i NaN generano un WARNING (vanno imputati);
      - 'post': i NaN nelle feature ammesse sono un ERRORE (frame da dare al
        modello dopo l'imputazione: non devono esserci valori mancanti).
    """
    if stage not in ("pre", "post"):
        raise ValueError(f"stage non ammesso: {stage!r} (usare 'pre' o 'post')")
    errors: list[str] = []
    warnings: list[str] = []

    if TIMESTAMP_COLUMN not in df.columns:
        return ContractReport(
            False, errors=[f"colonna '{TIMESTAMP_COLUMN}' assente"]
        )

    ts = pd.to_datetime(df[TIMESTAMP_COLUMN])
    # Contratto UTC: timestamp senza timezone NON ammessi (silenziosamente
    # accettarli aprirebbe a interpretazioni locali dei confini temporali)
    if getattr(ts.dtype, "tz", None) is None:
        errors.append(
            f"{TIMESTAMP_COLUMN} senza timezone: il contratto richiede "
            "timestamp tz-aware UTC"
        )
    elif str(ts.dtype.tz) != "UTC":
        errors.append(f"{TIMESTAMP_COLUMN} non in UTC: {ts.dtype.tz}")
    if ts.duplicated().any():
        errors.append(f"{TIMESTAMP_COLUMN} contiene duplicati")
    if not ts.is_monotonic_increasing:
        errors.append("timestamp non ordinato in modo crescente")
    diffs = ts.diff().dropna()
    if len(diffs) and not (diffs == pd.Timedelta(hours=1)).all():
        bad = int((diffs != pd.Timedelta(hours=1)).sum())
        errors.append(f"griglia oraria non continua: {bad} gap/salti")

    missing = [c for c in MODEL_FEATURE_NAMES if c not in df.columns]
    if missing:
        errors.append(f"feature di contratto assenti dal frame: {missing}")

    for c in RESERVED_FEATURE_NAMES:
        if c in df.columns and df[c].notna().any():
            errors.append(
                f"feature riservata '{c}' contiene valori non NULL: non e' "
                "ancora contrattualizzata per l'uso nei modelli"
            )

    if TARGET_COLUMN in df.columns:
        vals = set(pd.unique(df[TARGET_COLUMN].dropna()))
        if not vals <= {0, 1, 0.0, 1.0}:
            errors.append(f"{TARGET_COLUMN} non binario: {sorted(vals)[:5]}")
    elif len(df):
        warnings.append(f"colonna '{TARGET_COLUMN}' assente (solo inferenza)")

    present = [c for c in MODEL_FEATURE_NAMES if c in df.columns]
    n_nan = int(df[present].isna().sum().sum()) if present else 0
    if n_nan and stage == "pre":
        warnings.append(
            f"{n_nan} NaN presenti: applicare l'imputazione causale "
            f"'{IMPUTATION_POLICY}' PRIMA dell'inferenza "
            "(stage='post' li trattera' come errore)"
        )
    elif n_nan and stage == "post":
        errors.append(
            f"{n_nan} NaN residui DOPO l'imputazione: frame non conforme "
            f"per l'inferenza (stage='post')"
        )

    return ContractReport(not errors, errors, warnings)


def apply_imputation(df: pd.DataFrame) -> pd.DataFrame:
    """Imputazione causale del contratto: ffill temporale + fillna(0).

    Identica a ``scripts/predict_risk.py``: mantenuta qui come riferimento
    D1 perche' D2/D3 dovranno usare QUESTA funzione (nessuna seconda
    implementazione parallela).

    PRECONDIZIONI (verificate, MAI riordinate silenziosamente): timestamp
    presente, tz-aware UTC, senza duplicati, in ordine temporale strettamente
    crescente, su GRIGLIA ORARIA CONTINUA (ogni intervallo esattamente 1h).
    L'ffill e' causale SOLO su un input ordinato e l'imputazione e' definita
    solo sulla griglia del contratto: un input non conforme solleva
    ValueError.
    Solo le feature AMMESSE: le riservate NON vengono imputate.
    """
    if TIMESTAMP_COLUMN not in df.columns:
        raise ValueError(f"colonna '{TIMESTAMP_COLUMN}' assente: impossibile imputare")
    ts = pd.to_datetime(df[TIMESTAMP_COLUMN])
    if getattr(ts.dtype, "tz", None) is None or str(getattr(ts.dtype, "tz", "")) != "UTC":
        raise ValueError(f"{TIMESTAMP_COLUMN} non e' tz-aware UTC: {ts.dtype}")
    if ts.duplicated().any():
        raise ValueError(f"{TIMESTAMP_COLUMN} contiene duplicati")
    if not ts.is_monotonic_increasing:
        raise ValueError(
            f"{TIMESTAMP_COLUMN} non ordinato in modo crescente: riordinare "
            "PRIMA di chiamare l'imputazione (l'ffill e' causale solo su "
            "input ordinato)"
        )
    # continuita' oraria: ogni intervallo esattamente 1h (contratto griglia)
    diffs = ts.diff().dropna()
    if len(diffs) and not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError(
            f"{TIMESTAMP_COLUMN}: griglia oraria non continua "
            f"({int((diffs != pd.Timedelta(hours=1)).sum())} intervalli != 1h). "
            "L'imputazione e' definita solo sulla griglia oraria del contratto"
        )
    out = df.copy()
    cols = [c for c in MODEL_FEATURE_NAMES if c in out.columns]
    out[cols] = out[cols].ffill().fillna(0)
    return out


def feature_frame_in_contract_order(df: pd.DataFrame) -> pd.DataFrame:
    """Riordina le colonne del frame nell'ordine canonico del contratto.

    Solo le feature AMMESSE: le riservate non entrano nel frame del modello.
    """
    cols = [c for c in MODEL_FEATURE_NAMES if c in df.columns]
    return df[cols]


def contract_summary() -> dict[str, Any]:
    """Sintesi machine-readable del contratto (per manifest/report)."""
    return {
        "contract_version": CONTRACT_VERSION,
        "prediction_instant": PREDICTION_INSTANT,
        "feature_windows_h": list(FEATURE_WINDOWS_H),
        "feature_window_sql": FEATURE_WINDOW_SQL,
        "instantaneous_semantics": INSTANTANEOUS_SEMANTICS,
        "target_column": TARGET_COLUMN,
        "target_horizon_h": TARGET_HORIZON_HOURS,
        "target_semantics": TARGET_SEMANTICS,
        "imputation": IMPUTATION_POLICY,
        "timestamp_contract": TIMESTAMP_CONTRACT,
        "feature_names": list(FEATURE_NAMES),
        "model_feature_names": list(MODEL_FEATURE_NAMES),
        "reserved_feature_names": list(RESERVED_FEATURE_NAMES),
        "id_columns": list(ID_COLUMNS),
        "bundle_required_keys": list(BUNDLE_REQUIRED_KEYS),
        "bundle_optional_keys": list(BUNDLE_OPTIONAL_KEYS),
        "bundle_model_types": list(BUNDLE_MODEL_TYPES),
    }


def check_feature_list(names: Sequence[str]) -> list[str]:
    """Restituisce le feature della lista NON ammesse ai modelli dal contratto."""
    return [c for c in names if c not in MODEL_FEATURE_NAMES]
