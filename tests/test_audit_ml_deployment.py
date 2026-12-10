"""Test dell'audit deployment ML (Fase D2 — scripts/audit_ml_deployment.py).

Verificano la FEDELTA' al codice reale:
- registry del selettore = mobile/models/xgboost/current/model.joblib;
- consumatore effettivo = predict_live.py (non predict_risk.py);
- stato deployment dipende dal modello SELEZIONATO, non dalla sola
  esistenza di bundle conformi.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from audit_ml_deployment import (  # noqa: E402
    CERTIFIED,
    LEGACY_UNCERTIFIED,
    NON_VERIFICATA,
    NO_USABLE_MODEL,
    SELECTOR_MODEL_TYPE,
    audit_artifact,
    build_report,
    simulate_current_selection,
)
from ml_contract import CONTRACT_VERSION, MODEL_FEATURE_NAMES  # noqa: E402


class _BoosterFake:
    """Stub con il nome 'xgboost' nel tipo, come un Booster reale."""

    def predict(self, X):  # noqa: N802
        return [0.1]


def _valid_bundle() -> dict:
    return {
        "contract_version": CONTRACT_VERSION,
        "model_type": "xgboost",
        "model": object(),
        "feature_names": list(MODEL_FEATURE_NAMES[:3]),
        "threshold": 0.5,
        "scaler": None,
        "lookback": None,
    }


def _dir_with(*files: tuple[str, object]) -> Path:
    import tempfile

    d = Path(tempfile.mkdtemp())
    for name, obj in files:
        joblib.dump(obj, d / name)
    return d


class TestPercorsiInferenzaDistinti:
    def test_booster_grezzo_compatibile_legacy_non_conforme_d1(self, tmp_path):
        f = tmp_path / "booster.pkl"
        joblib.dump(_BoosterFake(), f)
        a = audit_artifact(f)
        # NON contraddittorio: non conforme a D1 ma caricabile dal consumatore
        # EFFETTIVO (predict_live, ramo xgboost)
        assert a.conformita_d1 == LEGACY_UNCERTIFIED
        assert a.compatibilita_predict_live is True
        assert a.compatibilita_predict_risk is False
        assert a.compatibilita_semantica == NON_VERIFICATA

    def test_bundle_conforme_standard_non_legacy(self, tmp_path):
        f = tmp_path / "bundle.pkl"
        joblib.dump(_valid_bundle(), f)
        a = audit_artifact(f)
        assert a.conformita_d1 == CERTIFIED
        assert a.compatibilita_predict_risk is True
        # predict_live non gestisce i bundle dict
        assert a.compatibilita_predict_live is False

    def test_bundle_senza_versione_non_conforme(self, tmp_path):
        b = _valid_bundle()
        del b["contract_version"]
        f = tmp_path / "legacy_bundle.pkl"
        joblib.dump(b, f)
        a = audit_artifact(f)
        assert a.conformita_d1 == LEGACY_UNCERTIFIED
        assert any("contract_version" in d for d in a.dettagli)

    def test_oggetto_sklearn_compatibile_legacy(self, tmp_path):
        from sklearn.ensemble import RandomForestClassifier

        f = tmp_path / "rf.pkl"
        joblib.dump(RandomForestClassifier(n_estimators=2), f)
        a = audit_artifact(f)
        assert a.conformita_d1 == LEGACY_UNCERTIFIED
        assert a.compatibilita_predict_live is True  # ramo predict_proba

    def test_file_illeggibile(self, tmp_path):
        f = tmp_path / "rotto.pkl"
        f.write_bytes(b"non un pickle")
        a = audit_artifact(f)
        assert a.conformita_d1 == LEGACY_UNCERTIFIED
        assert a.compatibilita_predict_live is False


class TestRegistryDelSelettore:
    def test_selector_model_type_e_xgboost(self):
        # fedelta' a nightly_job.select_model: get_model_manager("xgboost")
        assert SELECTOR_MODEL_TYPE == "xgboost"

    def test_registry_xgboost_presente_vince(self, tmp_path):
        current = tmp_path / SELECTOR_MODEL_TYPE / "current"
        current.mkdir(parents=True)
        joblib.dump(_BoosterFake(), current / "model.joblib")
        joblib.dump(_BoosterFake(), tmp_path / "fallback.pkl")
        sel = simulate_current_selection(tmp_path)
        assert sel["via_registry"] is not None
        assert "xgboost" in sel["selezionato"]
        assert sel["selezionato"].endswith("model.joblib")

    def test_registry_random_forest_non_usato_dal_selettore(self, tmp_path):
        # un registry random_forest NON viene consultato: la selezione cade
        # nel fallback, come nel comportamento reale
        rf = tmp_path / "random_forest" / "current"
        rf.mkdir(parents=True)
        joblib.dump(_BoosterFake(), rf / "model.joblib")
        joblib.dump(_BoosterFake(), tmp_path / "fallback.pkl")
        sel = simulate_current_selection(tmp_path)
        assert sel["via_registry"] is None
        assert sel["via_fallback_mtime"] is not None

    def test_registry_vuoto_fallback_mtime(self, tmp_path):
        joblib.dump(_BoosterFake(), tmp_path / "a.pkl")
        joblib.dump(_BoosterFake(), tmp_path / "b.pkl")
        sel = simulate_current_selection(tmp_path)
        assert sel["via_registry"] is None
        assert sel["via_fallback_mtime"] is not None

    def test_nessun_modello(self, tmp_path):
        sel = simulate_current_selection(tmp_path)
        assert sel["selezionato"] is None


class TestStatoDeployment:
    def test_vuoto_no_usable_model(self, tmp_path):
        rep = build_report(tmp_path, tmp_path / "registry")
        assert rep["stato_deployment"] == NO_USABLE_MODEL

    def test_bundle_conforme_non_selezionato_non_certifica(self, tmp_path):
        # bundle D1 conforme + Booster piu' RECENTE: la selezione mtime cade
        # sul Booster -> il deployment NON e' CERTIFIED
        joblib.dump(_valid_bundle(), tmp_path / "certificato.pkl")
        import os
        import time

        raw = tmp_path / "grezzo.pkl"
        joblib.dump(_BoosterFake(), raw)
        old = time.time() - 100
        os.utime(tmp_path / "certificato.pkl", (old, old))
        rep = build_report(tmp_path, tmp_path / "registry")
        assert rep["stato_deployment"] == LEGACY_UNCERTIFIED
        assert rep["selezione_attuale_simulata"]["stato"] == LEGACY_UNCERTIFIED
        assert "grezzo" in rep["selezione_attuale_simulata"]["selezionato"]

    def test_bundle_conforme_selezionato_certified(self, tmp_path):
        current = tmp_path / SELECTOR_MODEL_TYPE / "current"
        current.mkdir(parents=True)
        joblib.dump(_valid_bundle(), current / "model.joblib")
        rep = build_report(tmp_path, tmp_path / "registry")
        # selezionato conforme D1, MA il consumatore effettivo (predict_live)
        # non gestisce i bundle dict: il deployment resta non certificato
        # finche' il consumatore non verra' aggiornato in D2
        assert rep["stato_deployment"] == NO_USABLE_MODEL
        assert rep["selezione_attuale_simulata"]["stato"] == CERTIFIED

    def test_selezionato_non_caricabile_no_usable_model(self, tmp_path):
        bad = tmp_path / "bad.pkl"
        bad.write_bytes(b"pickle rotto")
        import os
        import time

        os.utime(bad, (time.time() + 50, time.time() + 50))
        rep = build_report(tmp_path, tmp_path / "registry")
        assert rep["stato_deployment"] == NO_USABLE_MODEL

    def test_stati_separati_artefatto_selezione_deployment(self, tmp_path):
        joblib.dump(_BoosterFake(), tmp_path / "grezzo.pkl")
        rep = build_report(tmp_path, tmp_path / "registry")
        a = rep["artefatti"][0]
        assert a["conformita_d1"] == LEGACY_UNCERTIFIED
        assert rep["selezione_attuale_simulata"]["stato"] == LEGACY_UNCERTIFIED
        assert rep["stato_deployment"] == LEGACY_UNCERTIFIED


class TestContinuitaMisurata:
    def test_continuita_non_dichiarata_garantita(self, tmp_path):
        rep = build_report(tmp_path, tmp_path / "registry")
        cont = rep["continuita_misurata"]
        assert "NON GARANTITA" in cont["continuita_attuale"]
        assert cont["continuita_attuale"] != cont["continuita_desiderata_d2"]
        assert any("sys.exit" in p for p in cont["punti_di_uscita_con_errore"])

    def test_registri_distinti(self, tmp_path):
        (tmp_path / "registry").mkdir()
        (tmp_path / "registry" / "m.json").write_text("{}", encoding="utf-8")
        rep = build_report(tmp_path, tmp_path / "registry")
        reg = rep["registri_distinti"]
        # tre registri mai confusi
        assert "xgboost" in reg["registry_del_selettore"]
        assert reg["manifest_json"][0]["ruolo"].startswith("manifest NON operativo")
        assert "nessun job" in reg["mlflow_tracking"]["ruolo"].lower()
        # il manifest usa SOLO il registry_dir passato (non quello globale)
        assert str(tmp_path / "registry") in reg["manifest_json"][0]["path"]


class TestRiusoRegoleD1:
    def test_usa_validate_bundle_del_contratto(self):
        import audit_ml_deployment as amd

        assert amd.validate_bundle.__module__ == "ml_contract"
