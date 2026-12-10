"""Test del contratto ML unificato (Fase D1 — src/ml_contract.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_contract import (  # noqa: E402
    BUNDLE_MODEL_TYPES,
    BUNDLE_OPTIONAL_KEYS,
    BUNDLE_REQUIRED_KEYS,
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    FEATURE_WINDOWS_H,
    TARGET_COLUMN,
    TARGET_HORIZON_HOURS,
    TIMESTAMP_COLUMN,
    apply_imputation,
    check_feature_list,
    contract_summary,
    feature_frame_in_contract_order,
    validate_bundle,
    validate_feature_frame,
)


def _frame(n_hours: int = 10, with_target: bool = True) -> pd.DataFrame:
    ts = pd.date_range("2026-12-01", periods=n_hours, freq="h", tz="UTC")
    data = {TIMESTAMP_COLUMN: ts}
    for c in FEATURE_NAMES:
        data[c] = np.arange(n_hours, dtype=float)
    df = pd.DataFrame(data)
    if with_target:
        df[TARGET_COLUMN] = (np.arange(n_hours) % 5 == 0).astype(int)
    return df


def _bundle(**overrides) -> dict:
    bundle = {
        "model_type": "xgboost",
        "model": object(),
        "feature_names": list(FEATURE_NAMES[:5]),
        "threshold": 0.51,
        "scaler": None,
        "lookback": None,
    }
    bundle.update(overrides)
    return bundle


class TestContrattoTemporale:
    def test_finestre_e_orizzonte_documentati(self):
        assert FEATURE_WINDOWS_H == (6, 12, 24, 48)
        assert TARGET_HORIZON_HOURS == 6
        assert TARGET_COLUMN == "Target_Allarme"

    def test_summary_machine_readable(self):
        s = contract_summary()
        assert s["contract_version"].startswith("1.0.0")
        assert s["target_horizon_h"] == 6
        assert s["feature_names"] == list(FEATURE_NAMES)


class TestSchemaFeature:
    def test_nessun_duplicato(self):
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))

    def test_feature_chiave_presenti(self):
        # feature della vista sperimentale post-PR #49/#57
        for c in ("numero_eventi", "eventi_ultime_48h", "is_data_complete",
                  "eventi_catalogo_6h", "ora_del_giorno", "bvalue_rolling_24h"):
            assert c in FEATURE_NAMES

    def test_feature_fuori_contratto_rilevate(self):
        assert check_feature_list(["numero_eventi", "colonna_inventata"]) == [
            "colonna_inventata"
        ]

    def test_spec_complete(self):
        for f in FEATURE_SCHEMA:
            assert f.kind in {"counter", "statistic", "flag", "calendar", "reserved"}
            if f.kind in ("counter", "statistic", "flag") and f.window_h is not None:
                assert f.window_h in FEATURE_WINDOWS_H


class TestValidazioneBundle:
    def test_bundle_valido(self):
        rep = validate_bundle(_bundle())
        assert rep.ok, rep.errors
        assert rep.warnings  # dataset_max_ts assente -> warning

    def test_chiavi_obbligatorie(self):
        for key in BUNDLE_REQUIRED_KEYS:
            b = _bundle()
            del b[key]
            rep = validate_bundle(b)
            assert not rep.ok
            assert any(key in e for e in rep.errors)

    def test_model_type_non_ammesso(self):
        rep = validate_bundle(_bundle(model_type="gradient_boosting"))
        assert not rep.ok
        assert any("model_type" in e for e in rep.errors)

    def test_threshold_fuori_range(self):
        assert not validate_bundle(_bundle(threshold=1.5)).ok
        assert not validate_bundle(_bundle(threshold="x")).ok

    def test_feature_fuori_contratto_rifiutata(self):
        rep = validate_bundle(_bundle(feature_names=["feature_ghost"]))
        assert not rep.ok
        assert any("fuori contratto" in e for e in rep.errors)

    def test_feature_duplicate_rifiutate(self):
        rep = validate_bundle(_bundle(feature_names=["numero_eventi", "numero_eventi"]))
        assert not rep.ok

    def test_lookback_non_valido(self):
        assert not validate_bundle(_bundle(lookback=-3)).ok
        assert not validate_bundle(_bundle(lookback=2.5)).ok

    def test_scaler_senza_transform_rifiutato(self):
        rep = validate_bundle(_bundle(scaler="non_uno_scaler"))
        assert not rep.ok

    def test_bundle_non_mapping(self):
        assert not validate_bundle([1, 2, 3]).ok

    def test_model_types_documentati(self):
        assert set(BUNDLE_MODEL_TYPES) == {"xgboost", "random_forest", "transformer"}
        assert "scaler" in BUNDLE_OPTIONAL_KEYS


class TestValidazioneFrame:
    def test_frame_valido(self):
        rep = validate_feature_frame(_frame())
        assert rep.ok, rep.errors

    def test_timestamp_assente(self):
        df = _frame().drop(columns=[TIMESTAMP_COLUMN])
        assert not validate_feature_frame(df).ok

    def test_timestamp_non_ordinato(self):
        df = _frame()
        df.iloc[0], df.iloc[1] = df.iloc[1].copy(), df.iloc[0].copy()
        rep = validate_feature_frame(df)
        assert not rep.ok

    def test_gap_griglia_oraria(self):
        df = _frame(n_hours=20)
        df = df.drop(index=10).reset_index(drop=True)
        rep = validate_feature_frame(df)
        assert not rep.ok
        assert any("griglia" in e for e in rep.errors)

    def test_feature_assenti(self):
        df = _frame().drop(columns=["eventi_ultime_6h"])
        rep = validate_feature_frame(df)
        assert not rep.ok
        assert any("eventi_ultime_6h" in e for e in rep.errors)

    def test_target_non_binario(self):
        df = _frame()
        df[TARGET_COLUMN] = 3
        assert not validate_feature_frame(df).ok

    def test_target_assente_in_inferenza(self):
        rep = validate_feature_frame(_frame(with_target=False))
        assert rep.ok
        assert any("inferenza" in w for w in rep.warnings)

    def test_nan_segnalati(self):
        df = _frame()
        df.loc[3, "numero_eventi"] = np.nan
        rep = validate_feature_frame(df)
        assert rep.ok  # i NaN non invalidano: vanno imputati prima
        assert any("NaN" in w for w in rep.warnings)


class TestImputazioneEOrdine:
    def test_imputazione_causale(self):
        df = _frame()
        df.loc[2, "numero_eventi"] = np.nan
        df.loc[5, "energia_max"] = np.nan
        out = apply_imputation(df)
        # ffill: il NaN prende il valore PRECEDENTE (causale)
        assert out.loc[2, "numero_eventi"] == df.loc[1, "numero_eventi"]
        assert out.loc[5, "energia_max"] == df.loc[4, "energia_max"]

    def test_imputazione_primo_valore(self):
        df = _frame()
        df.loc[0, "numero_eventi"] = np.nan
        out = apply_imputation(df)
        # nessun valore precedente: fillna(0)
        assert out.loc[0, "numero_eventi"] == 0.0
        assert not out[list(FEATURE_NAMES)].isna().any().any()

    def test_ordine_canonico(self):
        df = _frame()
        reordered = feature_frame_in_contract_order(df)
        assert list(reordered.columns) == list(FEATURE_NAMES)

    def test_imputazione_non_tocca_timestamp(self):
        df = _frame()
        out = apply_imputation(df)
        assert (out[TIMESTAMP_COLUMN] == df[TIMESTAMP_COLUMN]).all()


class TestCoerenzaDocumento:
    def test_documento_dichiara_le_stesse_feature(self):
        doc = (
            PROJECT_ROOT / "docs" / "CONTRATTO_ML.md"
        ).read_text(encoding="utf-8")
        # ogni feature del contratto e' citata nel documento
        for c in FEATURE_NAMES:
            assert f"`{c}`" in doc, f"feature {c} non documentata"
        for key in ("threshold", "scaler", "lookback", "dataset_max_ts"):
            assert key in doc
