"""Test del contratto ML unificato (Fase D1 — src/ml_contract.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_contract import (  # noqa: E402
    BUNDLE_MODEL_TYPES,
    CONTRACT_VERSION,
    MODEL_FEATURE_NAMES,
    RESERVED_FEATURE_NAMES,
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
        # le riservate sono sempre NULL nella vista: non imputate, non usate
        if c in RESERVED_FEATURE_NAMES:
            data[c] = np.full(n_hours, np.nan)
        else:
            data[c] = np.arange(n_hours, dtype=float)
    df = pd.DataFrame(data)
    if with_target:
        df[TARGET_COLUMN] = (np.arange(n_hours) % 5 == 0).astype(int)
    return df


def _bundle(**overrides) -> dict:
    bundle = {
        "contract_version": CONTRACT_VERSION,
        "model_type": "xgboost",
        "model": object(),
        "feature_names": list(MODEL_FEATURE_NAMES[:5]),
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
        assert not out[list(MODEL_FEATURE_NAMES)].isna().any().any()

    def test_imputazione_lascia_le_riservate_NULL(self):
        df = _frame()
        out = apply_imputation(df)
        for c in RESERVED_FEATURE_NAMES:
            assert out[c].isna().all(), f"la riservata {c} non deve essere imputata"

    def test_imputazione_input_disordinato_rifiutata(self):
        df = _frame()
        shuffled = df.iloc[::-1].reset_index(drop=True)
        with pytest.raises(ValueError, match="ordinato"):
            apply_imputation(shuffled)

    def test_imputazione_duplicati_rifiutata(self):
        df = _frame(n_hours=10)
        df.loc[9, TIMESTAMP_COLUMN] = df.loc[8, TIMESTAMP_COLUMN]
        with pytest.raises(ValueError, match="duplicati"):
            apply_imputation(df)

    def test_imputazione_griglia_non_continua_rifiutata(self):
        # intervalli irregolari: l'imputazione e' definita SOLO sulla griglia
        # oraria del contratto, anche se la serie e' ordinata
        df = _frame(n_hours=20)
        df = df.drop(index=10).reset_index(drop=True)  # gap di 2h
        with pytest.raises(ValueError, match="griglia oraria"):
            apply_imputation(df)

    def test_imputazione_timestamp_nativo_rifiutato(self):
        df = _frame()
        df[TIMESTAMP_COLUMN] = df[TIMESTAMP_COLUMN].dt.tz_localize(None)
        with pytest.raises(ValueError, match="UTC"):
            apply_imputation(df)

    def test_ordine_canonico(self):
        df = _frame()
        reordered = feature_frame_in_contract_order(df)
        assert list(reordered.columns) == list(MODEL_FEATURE_NAMES)
        assert not (set(RESERVED_FEATURE_NAMES) & set(reordered.columns))

    def test_imputazione_non_tocca_timestamp(self):
        df = _frame()
        out = apply_imputation(df)
        assert (out[TIMESTAMP_COLUMN] == df[TIMESTAMP_COLUMN]).all()


class TestRevisioneSemantica:
    """Correzioni richieste dalla revisione severa della D1."""

    def test_riservate_separate_dalle_ammesse(self):
        assert "bvalue_rolling_24h" in RESERVED_FEATURE_NAMES
        assert "bvalue_rolling_24h" not in MODEL_FEATURE_NAMES
        assert set(MODEL_FEATURE_NAMES) & set(RESERVED_FEATURE_NAMES) == set()

    def test_bundle_con_feature_riservata_rifiutato(self):
        rep = validate_bundle(
            _bundle(feature_names=list(MODEL_FEATURE_NAMES[:4]) + ["bvalue_rolling_24h"])
        )
        assert not rep.ok
        assert any("RISERVATE" in e for e in rep.errors)

    def test_bundle_legacy_senza_contract_version_non_conforme(self):
        b = _bundle()
        del b["contract_version"]
        rep = validate_bundle(b)
        assert not rep.ok
        assert any("LEGACY" in e for e in rep.errors)

    def test_bundle_contract_version_errata_rifiutata(self):
        rep = validate_bundle(_bundle(contract_version="0.9.0-pre-d1"))
        assert not rep.ok
        assert any("incompatibile" in e for e in rep.errors)

    def test_schema_combacia_con_la_vista_sql_effettiva(self):
        """FEATURE_SCHEMA deve corrispondere ALLA PROIEZIONE REALE della vista
        (rambo finale della UNION in ingest_runs_to_db.py): né colonne
        mancanti né aggiuntive."""
        import re
        sql = (PROJECT_ROOT / "ingest_runs_to_db.py").read_text(encoding="utf-8")
        # ramo finale della UNION: lista piatta di colonne
        m = re.search(
            r"UNION ALL\s*\n\s*SELECT\s*(.*?)\s*FROM generated_features;",
            sql, re.DOTALL,
        )
        assert m, "ramo finale della vista non trovato in ingest_runs_to_db.py"
        cols = []
        for raw in m.group(1).split(","):
            name = raw.strip().split()[-1].rstrip()
            assert re.fullmatch(r"[A-Za-z_0-9]+", name), f"colonna non parsabile: {raw!r}"
            cols.append(name)
        view_features = [c for c in cols if c not in ("timestamp", "Target_Allarme")]
        # confronto ORDINATO: la vista e' la fonte dell'ordine canonico
        # (train_risk_model usa le colonne della vista in quest'ordine)
        assert view_features == list(FEATURE_NAMES), (
            f"divergenze vista/contratto — in vista e non in contratto: "
            f"{sorted(set(view_features) - set(FEATURE_NAMES))}, in contratto "
            f"e non in vista: {sorted(set(FEATURE_NAMES) - set(view_features))}, "
            f"ORDINE DIVERSO in posizione "
            f"{[i for i, (a, b) in enumerate(zip(view_features, FEATURE_NAMES)) if a != b][:5]}"
        )
        # le ammesse sono la sequenza della vista senza le riservate
        assert list(MODEL_FEATURE_NAMES) == [
            c for c in view_features if c not in RESERVED_FEATURE_NAMES
        ]

    def test_timestamp_nativo_rifiutato(self):
        df = _frame()
        df[TIMESTAMP_COLUMN] = df[TIMESTAMP_COLUMN].dt.tz_localize(None)
        rep = validate_feature_frame(df)
        assert not rep.ok
        assert any("timezone" in e for e in rep.errors)

    def test_timestamp_non_utc_rifiutato(self):
        df = _frame()
        df[TIMESTAMP_COLUMN] = df[TIMESTAMP_COLUMN].dt.tz_convert("Europe/Rome")
        rep = validate_feature_frame(df)
        assert not rep.ok
        assert any("UTC" in e for e in rep.errors)

    def test_timestamp_duplicati_rifiutati(self):
        df = _frame(n_hours=10)
        df.loc[9, TIMESTAMP_COLUMN] = df.loc[8, TIMESTAMP_COLUMN]
        rep = validate_feature_frame(df)
        assert not rep.ok
        assert any("duplicati" in e for e in rep.errors)

    def test_riservata_non_null_rifiutata(self):
        df = _frame()
        df["bvalue_rolling_24h"] = 1.2
        rep = validate_feature_frame(df)
        assert not rep.ok
        assert any("riservata" in e for e in rep.errors)

    def test_stage_post_nan_errore(self):
        df = _frame()
        df.loc[3, "numero_eventi"] = np.nan
        pre = validate_feature_frame(df, stage="pre")
        assert pre.ok
        assert any("NaN" in w for w in pre.warnings)
        post = validate_feature_frame(df, stage="post")
        assert not post.ok
        assert any("DOPO" in e for e in post.errors)

    def test_stage_non_ammesso_rifiutato(self):
        with pytest.raises(ValueError, match="stage"):
            validate_feature_frame(_frame(), stage="altro")

    def test_frame_post_imputazione_valido(self):
        df = _frame()
        df.loc[3, "numero_eventi"] = np.nan
        out = apply_imputation(df)
        assert validate_feature_frame(out, stage="post").ok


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
