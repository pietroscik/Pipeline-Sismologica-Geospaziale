"""Test dell'audit deployment ML (Fase D2 — scripts/audit_ml_deployment.py)."""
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
    NO_USABLE_MODEL,
    audit_artifact,
    build_report,
    simulate_current_selection,
)
from ml_contract import CONTRACT_VERSION, MODEL_FEATURE_NAMES  # noqa: E402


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


class TestClassificazioneArtefatti:
    def test_bundle_conforme_certified(self, tmp_path):
        f = tmp_path / "bundle_ok.pkl"
        joblib.dump(_valid_bundle(), f)
        a = audit_artifact(f)
        assert a.stato == CERTIFIED
        assert a.formato == "bundle_dict"

    def test_oggetto_grezzo_legacy(self, tmp_path):
        f = tmp_path / "raw.pkl"
        joblib.dump(object(), f)  # non un dict: Booster grezzo o simili
        a = audit_artifact(f)
        assert a.stato == LEGACY_UNCERTIFIED
        assert a.formato.startswith("raw_")
        assert "predict_risk" in a.motivo

    def test_bundle_senza_contract_version_legacy(self, tmp_path):
        b = _valid_bundle()
        del b["contract_version"]
        f = tmp_path / "legacy_bundle.pkl"
        joblib.dump(b, f)
        a = audit_artifact(f)
        assert a.stato == LEGACY_UNCERTIFIED
        assert any("contract_version" in e for e in a.errori_contratto)

    def test_file_illeggibile_legacy(self, tmp_path):
        f = tmp_path / "rotto.pkl"
        f.write_bytes(b"non un pickle")
        a = audit_artifact(f)
        assert a.stato == LEGACY_UNCERTIFIED
        assert "caricamento" in a.motivo

    def test_consumatori_dichiarati(self, tmp_path):
        f = tmp_path / "b.pkl"
        joblib.dump(_valid_bundle(), f)
        a = audit_artifact(f)
        assert "nightly_job" in " ".join(a.consumatori_attuali)


class TestSimulazioneSelezione:
    def test_vuota_nessun_modello(self, tmp_path):
        sel = simulate_current_selection(tmp_path)
        assert sel["selezionato"] is None
        rep = build_report(tmp_path)
        assert rep["stato_deployment"] == NO_USABLE_MODEL

    def test_registry_joblib_presente_vince(self, tmp_path):
        current = tmp_path / "random_forest" / "current"
        current.mkdir(parents=True)
        joblib.dump(_valid_bundle(), current / "model.joblib")
        # un .pkl piu' recente esiste, ma il registry ha precedenza
        joblib.dump(_valid_bundle(), tmp_path / "altro.pkl")
        sel = simulate_current_selection(tmp_path)
        assert sel["via_registry"] is not None
        assert "model.joblib" in sel["selezionato"]

    def test_fallback_mtime_senza_registry(self, tmp_path):
        joblib.dump(_valid_bundle(), tmp_path / "a.pkl")
        joblib.dump(object(), tmp_path / "b_raw.pkl")
        sel = simulate_current_selection(tmp_path)
        assert sel["via_registry"] is None
        assert sel["selezionato"] is not None
        assert sel["selezionato"].endswith(".pkl")

    def test_inferenza_standard_non_riuscirebbe_su_raw(self, tmp_path):
        joblib.dump(object(), tmp_path / "solo_raw.pkl")
        sel = simulate_current_selection(tmp_path)
        assert sel["selezionato"] is not None
        assert sel["inferenza_standard riuscirebbe"] is False

    def test_report_stato_certified_con_bundle_valido(self, tmp_path):
        joblib.dump(_valid_bundle(), tmp_path / "b.pkl")
        rep = build_report(tmp_path)
        assert rep["stato_deployment"] == CERTIFIED
        assert rep["nota_continuita"]  # continuita' sempre dichiarata


class TestCoerenzaContratto:
    def test_stati_documentati(self):
        assert {CERTIFIED, LEGACY_UNCERTIFIED, NO_USABLE_MODEL} == {
            "CERTIFIED", "LEGACY_UNCERTIFIED", "NO_USABLE_MODEL",
        }

    def test_usa_le_regole_d1_non_replicate(self):
        # l'audit riusa validate_bundle del contratto D1 (nessuna seconda
        # implementazione)
        import audit_ml_deployment as amd

        assert amd.validate_bundle.__module__ == "ml_contract"
