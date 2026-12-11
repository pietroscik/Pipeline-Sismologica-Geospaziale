"""Test della selezione modello in shadow mode (Fase D2)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from shadow_model_selection import (  # noqa: E402
    CERTIFIED,
    LEGACY_UNCERTIFIED,
    NO_USABLE_MODEL,
    UNVERIFIED,
    build_comparison,
    contract_select,
)
from ml_contract import CONTRACT_VERSION, MODEL_FEATURE_NAMES  # noqa: E402


def _booster_reale():
    import numpy as np
    import xgboost as xgb

    dtrain = xgb.DMatrix(np.array([[0.0], [1.0]]), label=[0, 1])
    return xgb.train(
        {"max_depth": 1, "eta": 1, "objective": "binary:logistic", "nthread": 1},
        dtrain, num_boost_round=1,
    )


def _bundle(d1: bool = True) -> dict:
    b = {
        "model_type": "xgboost",
        "model": object(),
        "feature_names": list(MODEL_FEATURE_NAMES[:3]),
        "threshold": 0.5,
        "scaler": None,
        "lookback": None,
    }
    if d1:
        b["contract_version"] = CONTRACT_VERSION
    return b


def _to_old(path: Path, seconds: int = 1000) -> None:
    old = time.time() - seconds
    import os

    os.utime(path, (old, old))


class TestSelettoreContratto:
    def test_bundle_certificato_piu_recente_vince(self, tmp_path):
        joblib.dump(_bundle(), tmp_path / "cert_ok.pkl")
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        _to_old(tmp_path / "grezzo.pkl", 500)
        sel = contract_select(tmp_path)
        assert sel["stato"] == CERTIFIED
        assert "cert_ok" in sel["selezionato"]

    def test_bundle_certificato_piu_vecchio_non_vince_su_piu_recente(self, tmp_path):
        joblib.dump(_bundle(), tmp_path / "cert_vecchio.pkl")
        joblib.dump(_bundle(), tmp_path / "cert_recente.pkl")
        _to_old(tmp_path / "cert_vecchio.pkl", 5000)
        sel = contract_select(tmp_path)
        assert "cert_recente" in sel["selezionato"]

    def test_solo_legacy_compatibile_transitorio(self, tmp_path):
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        sel = contract_select(tmp_path)
        assert sel["stato"] == LEGACY_UNCERTIFIED
        assert "transitoria" in sel["motivo"].lower()

    def test_solo_pth_verifica_pendente(self, tmp_path):
        (tmp_path / "model.pth").write_bytes(b"PK\x03\x04torch" + b"\x00" * 16)
        sel = contract_select(tmp_path)
        assert sel["stato"] == UNVERIFIED

    def test_vuoto_no_usable_model(self, tmp_path):
        sel = contract_select(tmp_path)
        assert sel["stato"] == NO_USABLE_MODEL
        assert sel["selezionato"] is None

    def test_bundle_non_conforme_non_certificato(self, tmp_path):
        # bundle senza contract_version: NON e' CERTIFIED; se e' un dict,
        # predict_live non lo gestisce -> non e' nemmeno legacy compatibile
        joblib.dump(_bundle(d1=False), tmp_path / "bundle_legacy.pkl")
        sel = contract_select(tmp_path)
        assert sel["stato"] == NO_USABLE_MODEL

    def test_determinismo_stessa_configurazione(self, tmp_path):
        joblib.dump(_bundle(), tmp_path / "cert.pkl")
        s1 = contract_select(tmp_path)
        s2 = contract_select(tmp_path)
        assert s1["selezionato"] == s2["selezionato"]
        assert s1["stato"] == s2["stato"]

    def test_policy_documentata(self, tmp_path):
        sel = contract_select(tmp_path)
        assert "CERTIFIED" in sel["policy"]
        assert "transitorio" in sel["policy"]


class TestConfrontoPrimaDopo:
    def test_divergenza_attesa_se_le_selezioni_differiscono(self, tmp_path):
        # attuale: fallback mtime -> grezzo; contratto: stesso grezzo
        # (policy transitoria) -> nessuna divergenza in questo caso limite
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert rep["prima_selezione_attuale"]["selezionato"].endswith("grezzo.pkl")
        assert rep["dopo_selezione_contratto"]["selezionato"].endswith("grezzo.pkl")
        assert rep["divergenza"] is False

    def test_divergenza_con_bundle_conforme_non_selezionato(self, tmp_path):
        # attuale (mtime): grezzo piu' recente; contratto: bundle CERTIFIED
        joblib.dump(_bundle(), tmp_path / "cert.pkl")
        raw = tmp_path / "grezzo.pkl"
        joblib.dump(_booster_reale(), raw)
        _to_old(tmp_path / "cert.pkl", 500)
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert rep["prima_selezione_attuale"]["selezionato"].endswith("grezzo.pkl")
        assert rep["dopo_selezione_contratto"]["selezionato"].endswith("cert.pkl")
        assert rep["dopo_selezione_contratto"]["stato"] == CERTIFIED
        assert rep["divergenza"] is True
        assert "transizione" in rep["nota"]

    def test_modalita_shadow_dichiarata(self, tmp_path):
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert "SHADOW" in rep["modalita"]
        assert "NESSUNA modifica runtime" in rep["modalita"]
        # la continuita' misurata e' inclusa nel confronto
        assert "NON GARANTITA" in rep["continuita_misurata"]["continuita_attuale"]

    def test_manifest_usa_solo_registri_passati(self, tmp_path):
        (tmp_path / "registry").mkdir()
        (tmp_path / "registry" / "m.json").write_text("{}", encoding="utf-8")
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert str(tmp_path / "registry") in rep["manifest_registry"][0]["path"]


class TestRiusoRegole:
    def test_nessuna_regola_replicata(self):
        # la classificazione D1 e la simulazione arrivano dall'audit D2
        import shadow_model_selection as sms

        assert sms.audit_artifact.__module__ == "audit_ml_deployment"
        assert sms.simulate_current_selection.__module__ == "audit_ml_deployment"
