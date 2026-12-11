"""Test della selezione modello in shadow mode (Fase D2) e della revisione
post-merge (quattro stati canonici, robustezza, shadow execution)."""
from __future__ import annotations

import json as jsonlib
import os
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
    POLICY_VERSION,
    UNVERIFIED,
    build_comparison,
    contract_select,
    main,
)
from audit_ml_deployment import (  # noqa: E402
    DEPLOYMENT_UNVERIFIED as AUDIT_UNVERIFIED,
    NO_USABLE_MODEL as AUDIT_NO_USABLE,
)
from ml_contract import CONTRACT_VERSION, MODEL_FEATURE_NAMES  # noqa: E402


def _booster_reale():
    """Booster XGBoost autentico (mini-training): criterio runtime esatto."""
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
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert rep["prima_selezione_attuale"]["selezionato"].endswith("grezzo.pkl")
        assert rep["dopo_selezione_contratto"]["selezionato"].endswith("grezzo.pkl")
        assert rep["divergenza"] is False

    def test_divergenza_con_bundle_conforme_non_selezionato(self, tmp_path):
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
        assert "NON GARANTITA" in rep["continuita_misurata"]["continuita_attuale"]

    def test_manifest_usa_solo_registri_passati(self, tmp_path):
        (tmp_path / "registry").mkdir()
        (tmp_path / "registry" / "m.json").write_text("{}", encoding="utf-8")
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert str(tmp_path / "registry") in rep["manifest_registry"][0]["path"]


class TestQuattroStatiSelezioneAttuale:
    """La selezione attuale NON accorpa i casi in LEGACY_UNCERTIFIED:
    segue la regola canonica a quattro stati dell'audit D2."""

    def _stato_attuale(self, tmp_path):
        rep = build_comparison(tmp_path, tmp_path / "registry")
        return rep["prima_selezione_attuale"]["stato"], rep

    def test_pth_compatibilita_non_verificata(self, tmp_path):
        (tmp_path / "model.pth").write_bytes(b"PK\x03\x04torch" + b"\x00" * 16)
        stato, _ = self._stato_attuale(tmp_path)
        assert stato == AUDIT_UNVERIFIED  # NON LEGACY_UNCERTIFIED

    def test_pickle_corrotto_incompatibilita_verificata(self, tmp_path):
        (tmp_path / "rotto.pkl").write_bytes(b"pickle rotto")
        stato, _ = self._stato_attuale(tmp_path)
        assert stato == AUDIT_NO_USABLE

    def test_bundle_dict_incompatibile_con_predict_live(self, tmp_path):
        # bundle conforme D1 selezionato dal mtime: il consumatore attuale
        # NON lo carica -> NO_USABLE_MODEL (non LEGACY_UNCERTIFIED)
        joblib.dump(_bundle(), tmp_path / "bundle.pkl")
        stato, _ = self._stato_attuale(tmp_path)
        assert stato == AUDIT_NO_USABLE

    def test_booster_legacy_effettivamente_compatibile(self, tmp_path):
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        stato, _ = self._stato_attuale(tmp_path)
        assert stato == LEGACY_UNCERTIFIED

    def test_assenza_totale_modelli(self, tmp_path):
        stato, _ = self._stato_attuale(tmp_path)
        assert stato == AUDIT_NO_USABLE

    def test_corrispondenza_audit_d2(self, tmp_path):
        # coerenza FORTE audit/selettore sul MEDESIMO artefatto:
        # percorso, SHA-256 e classificazione canonica deployment_state_for
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        rep = build_comparison(tmp_path, tmp_path / "registry")
        attuale = rep["prima_selezione_attuale"]
        dopo = rep["dopo_selezione_contratto"]
        # 1. identita' del percorso dell'artefatto
        assert attuale["selezionato"] == dopo["selezionato"]
        # 2. corrispondenza SHA-256 (stesso file, stesso hash)
        assert attuale["sha256"] == dopo["sha256"]
        assert attuale["sha256"] is not None
        # 3. classificazione mediante deployment_state_for sul medesimo audit
        from audit_ml_deployment import audit_artifact as audit_of
        from audit_ml_deployment import deployment_state_for

        audit = audit_of(Path(attuale["selezionato"]))
        assert deployment_state_for(audit) == attuale["stato"]
        # 4. uguaglianza dello stato restituito dai due percorsi
        assert attuale["stato"] == dopo["stato"]


class TestRobustezzaSelettore:
    def test_stabilita_a_parita_di_mtime(self, tmp_path):
        # due bundle conformi con lo STESSO mtime: tie-break lessicografico
        b1 = tmp_path / "cert_a.pkl"
        b2 = tmp_path / "cert_b.pkl"
        joblib.dump(_bundle(), b1)
        joblib.dump(_bundle(), b2)
        now = time.time()
        os.utime(b1, (now, now))
        os.utime(b2, (now, now))
        s1 = contract_select(tmp_path)
        s2 = contract_select(tmp_path)
        assert s1["selezionato"] == s2["selezionato"]
        assert "cert_a" in s1["selezionato"]  # tie-break deterministico

    def test_sha256_degli_selezionati(self, tmp_path):
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert rep["prima_selezione_attuale"]["sha256"]
        assert len(rep["prima_selezione_attuale"]["sha256"]) == 64
        assert rep["dopo_selezione_contratto"]["sha256"] == (
            rep["prima_selezione_attuale"]["sha256"]
        )

    def test_divergenza_artefatto_vs_divergenza_stato(self, tmp_path):
        # bundle CERTIFICATO non selezionato dal mtime: divergenza di
        # ARTEFATTO (grezzo vs cert) e anche di STATO
        joblib.dump(_bundle(), tmp_path / "cert.pkl")
        raw = tmp_path / "grezzo.pkl"
        joblib.dump(_booster_reale(), raw)
        _to_old(tmp_path / "cert.pkl", 500)
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert rep["divergenza_artefatto"] is True
        assert rep["divergenza_stato"] is True

    def test_divergenza_solo_artefatto_stato_uguale(self, tmp_path):
        joblib.dump(_booster_reale(), tmp_path / "a.pkl")
        b = tmp_path / "b.pkl"
        joblib.dump(_booster_reale(), b)
        _to_old(tmp_path / "a.pkl", 500)
        rep = build_comparison(tmp_path, tmp_path / "registry")
        assert (
            rep["prima_selezione_attuale"]["stato"]
            == rep["dopo_selezione_contratto"]["stato"]
        )
        assert rep["divergenza_stato"] is False

    def test_policy_version_tracciata(self, tmp_path):
        sel = contract_select(tmp_path)
        assert sel["policy_version"] == POLICY_VERSION

    def test_file_rimosso_prima_dell_hash(self, tmp_path):
        # artefatto rimosso DOPO la classificazione ma PRIMA dell'hash:
        # nessuna eccezione, errore registrato, hash non dichiarato
        from shadow_model_selection import _sha256

        f = tmp_path / "fantasma.pkl"
        f.write_bytes(b"x")
        f.unlink()  # rimosso prima dell'hash
        errori: list[str] = []
        assert _sha256(str(f), errori) is None
        assert any("sha256" in e for e in errori)

    def test_file_modificato_durante_l_hash(self, tmp_path, monkeypatch):
        # MODIFICA REALE DEL CONTENUTO durante la lettura, a DIMENSIONE
        # IDENTICA e con mtime RIPRISTINATO: il confronto fstat sul fd
        # (st_ctime_ns / st_ino) deve rifiutare l'hash — il vecchio check
        # (size, mtime) non l'avrebbe rilevata.
        import builtins
        import os as os_mod

        f = tmp_path / "instabile.pkl"
        ORIG = b"contenuto-iniziale"  # 18 byte
        MUTA = b"CONTENUTO-MUTATO!!"  # 18 byte: STESSA dimensione
        f.write_bytes(ORIG)
        mtime = f.stat().st_mtime

        real_open = builtins.open

        class _FileCheMutando:
            def __init__(self, fh):
                self._fh = fh
                self._mutato = False

            def fileno(self):
                return self._fh.fileno()

            def read(self, n=-1):
                data = self._fh.read(n)
                if data and not self._mutato:
                    self._mutato = True
                    # riscrive il file con contenuto DIVERSO ma stessa
                    # dimensione, ripristinando l'mtime originale
                    with real_open(f, "wb") as g:
                        g.write(MUTA)
                    os_mod.utime(f, (mtime, mtime))
                return data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._fh.close()
                return False

        def open_mutante(path, *a, **k):
            if str(path) == str(f):
                return _FileCheMutando(real_open(path, *a, **k))
            return real_open(path, *a, **k)

        monkeypatch.setattr(builtins, "open", open_mutante)
        from shadow_model_selection import _sha256

        errori: list[str] = []
        assert _sha256(str(f), errori) is None
        assert any("MODIFICATO" in e for e in errori)
        # il file e' realmente cambiato, con size identica e mtime ripristinato
        assert real_open(f, "rb").read() == MUTA
        assert f.stat().st_size == len(ORIG)
        assert f.stat().st_mtime == mtime

    def test_file_stabile_hash_dichiarato(self, tmp_path):
        # caso normale: file stabile durante la lettura -> hash dichiarato
        import hashlib as _hl

        f = tmp_path / "stabile.pkl"
        f.write_bytes(b"contenuto stabile")
        from shadow_model_selection import _sha256

        errori: list[str] = []
        h = _sha256(str(f), errori)
        assert h == _hl.sha256(b"contenuto stabile").hexdigest()
        assert not errori

    def test_candidati_presenti_ma_nessuno_selezionabile(self, tmp_path):
        # candidati con incompatibilita' VERIFICATA: NO_USABLE_MODEL
        # con candidati censiti (non lista vuota) e compatibilita' null
        (tmp_path / "rotto.pkl").write_bytes(b"pickle corrotto")
        sel = contract_select(tmp_path)
        assert sel["stato"] == NO_USABLE_MODEL
        assert sel["selezionato"] is None
        assert len(sel["candidati"]) == 1  # il candidato e' censito
        assert sel["sha256"] is None


class TestShadowExecution:
    def test_log_jsonl_append_only(self, tmp_path):
        joblib.dump(_booster_reale(), tmp_path / "grezzo.pkl")
        log = tmp_path / "shadow_log.jsonl"
        for _ in range(2):
            main(["--model-dir", str(tmp_path), "--log-jsonl", str(log)])
        righe = [
            jsonlib.loads(r) for r in log.read_text(encoding="utf-8").splitlines()
        ]
        assert len(righe) == 2  # append: due run, due righe
        assert len({r["run_id"] for r in righe}) == 2  # run_id unici
        for r in righe:
            assert r["timestamp_utc"] and r["contratto"] and r["policy_version"]
            assert r["selezione_legacy"] and r["selezione_contratto"]
            assert r["selezione_legacy_sha256"]
            assert r["divergenza_artefatto"] is False
            assert "motivo" in r and isinstance(r["errori"], list)

    def test_log_jsonl_valido_con_no_usable_model(self, tmp_path):
        # scenario DEGRADATO richiesto: pickle corrotto (candidato presente,
        # selezione NO_USABLE_MODEL) — la registrazione NON deve interrompersi
        # (StopIteration) e la compatibilita' deve essere null
        (tmp_path / "rotto.pkl").write_bytes(b"pickle corrotto")
        log = tmp_path / "shadow_log.jsonl"
        main(["--model-dir", str(tmp_path), "--log-jsonl", str(log)])
        righe = [jsonlib.loads(r) for r in log.read_text(encoding="utf-8").splitlines()]
        assert len(righe) == 1
        r = righe[0]
        assert r["selezione_contratto"] is None
        assert r["stato_d1"] == NO_USABLE_MODEL
        assert r["compatibilita_consumatore_effettivo"] is None
        assert r["selezione_contratto_sha256"] is None
        assert r["divergenza_artefatto"] is True  # attuale: nessun artefatto


class TestRiusoRegole:
    def test_nessuna_regola_replicata(self):
        import shadow_model_selection as sms

        assert sms.audit_artifact.__module__ == "audit_ml_deployment"
        assert sms.simulate_current_selection.__module__ == "audit_ml_deployment"
        assert sms.deployment_state_for.__module__ == "audit_ml_deployment"
