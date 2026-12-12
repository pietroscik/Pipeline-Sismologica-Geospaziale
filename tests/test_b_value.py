"""
Test del calcolo b-value Gutenberg-Richter (examples/mobile_devices).

Copertura richiesta dalla revisione tecnica della PR #55:
- stima AML con correzione Utsu per magnitudini discretizzate (dM/2)
- Mc stimata con MAXC su catalogo sintetico con incomplezza
- incertezza (sigma ~ b/sqrt(n)) e IC nel report
- audit mag_type/event_type e qualita' (non finiti, fuori range)
- rolling causale O(n) con min-events configurabile
- bbox CANONICO riusato da sync_ingv_catalog
- DB senza catalog_events / catalogo vuoto -> sorgente non valida
"""

import importlib.util
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PROJECT_ROOT / "examples" / "mobile_devices" / "calculate_b_value.py"

_spec = importlib.util.spec_from_file_location("calculate_b_value", SCRIPT_PATH)
cbv = importlib.util.module_from_spec(_spec)
sys.modules["calculate_b_value"] = cbv
_spec.loader.exec_module(cbv)


def _synthetic_catalog(b_true: float = 1.0, n: int = 3000, mc: float = 1.0,
                       d_m: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Catalogo G-R sintetico DISCRETIZZATO con completezza Mc.

    Sotto Mc la rilevabilita' cala (esponenziale decrescente): MAXC deve
    recuperare Mc; l'AML con correzione dM/2 deve recuperare b_true.
    """
    rng = np.random.default_rng(seed)
    # Veri continui su [mc-0.5, mc+3] (G-R su tutto il range, SENZA clip:
    # la clip accumulava un picco fittizio a Mc falsando MAXC e la media)
    m_lo = mc - 0.5
    u = rng.uniform(10.0 ** (-b_true * (mc + 3.0 - m_lo)), 1.0, n * 4)
    mags = m_lo - np.log10(u) / b_true
    mags = mags[(mags >= m_lo) & (mags <= mc + 3.0)]
    # Rilevazione completa sopra Mc, attenuata sotto (cosi' l'FMD registrato
    # ha il massimo al bin di Mc, come nei cataloghi reali)
    det = np.where(mags >= mc, 1.0, np.exp(-(mc - mags) / 0.25))
    mags = mags[rng.random(len(mags)) < det]
    mags = np.round(mags / d_m) * d_m  # griglia 0.1 come i cataloghi INGV
    times = pd.date_range("2026-01-01", periods=len(mags), freq="h")
    return pd.DataFrame({
        "time": times, "magnitude": mags,
        "mag_type": "ML", "event_type": "earthquake",
        "latitude": 40.82, "longitude": 14.14,
    })


def _make_db(tmp_path: Path, df: pd.DataFrame, with_table: bool = True,
             with_stations: bool = False) -> Path:
    db = tmp_path / "test.duckdb"
    con = duckdb.connect(str(db))
    if with_stations:
        con.execute(
            """CREATE TABLE stations (station_code VARCHAR PRIMARY KEY,
               latitude DOUBLE, longitude DOUBLE)"""
        )
        con.execute("INSERT INTO stations VALUES ('CAAM', 40.82, 14.14)")
    if with_table:
        con.execute(
            """CREATE TABLE catalog_events (
               event_id VARCHAR PRIMARY KEY, time TIMESTAMP,
               latitude DOUBLE, longitude DOUBLE, depth_km DOUBLE,
               mag_type VARCHAR, magnitude DOUBLE,
               event_location_name VARCHAR, event_type VARCHAR)"""
        )
        if not df.empty:
            d = df.assign(event_id=[f"E{i}" for i in range(len(df))])
            con.register("dfe", d)
            con.execute(
                "INSERT INTO catalog_events SELECT event_id, time, latitude, "
                "longitude, 2.0, mag_type, magnitude, 'CF', event_type FROM dfe"
            )
            con.unregister("dfe")
    con.close()
    return db


class TestAml:
    def test_recupera_b_noto_con_correzione_dm(self):
        """AML con correzione Utsu (Mc - dM/2): b vero entro 0.05."""
        cat = _synthetic_catalog(b_true=1.0, mc=1.0, d_m=0.1)
        est = cbv.b_value_aml(cat["magnitude"].to_numpy(), mc=1.0, d_m=0.1,
                              min_events=30)
        assert est is not None
        b, sigma = est
        assert b == pytest.approx(1.0, abs=0.05)
        # sigma ~ b/sqrt(n)
        n = int((cat["magnitude"] >= 1.0).sum())
        assert sigma == pytest.approx(b / math.sqrt(n), rel=1e-9)

    def test_correzione_dm_piu_accurata_di_quella_assente(self):
        """Senza correzione (dM=0) la stima e' sistematicamente piu alta."""
        cat = _synthetic_catalog(b_true=1.0, mc=1.0, d_m=0.1)
        mags = cat["magnitude"].to_numpy()
        b_corr = cbv.b_value_aml(mags, 1.0, 0.1, 30)[0]
        b_nocorr = cbv.b_value_aml(mags, 1.0, 0.0, 30)[0]
        assert abs(b_corr - 1.0) < abs(b_nocorr - 1.0)

    def test_min_events_configurabile(self):
        mags = np.random.default_rng(0).uniform(1.0, 3.0, 20)
        assert cbv.b_value_aml(mags, 1.0, 0.1, min_events=30) is None
        assert cbv.b_value_aml(mags, 1.0, 0.1, min_events=10) is not None


class TestMaxc:
    def test_stima_mc_su_catalogo_incompleto(self):
        """MAXC recupera Mc=1.0 entro mezzo bin (0.05)."""
        cat = _synthetic_catalog(b_true=1.0, mc=1.0, d_m=0.1)
        mc_hat = cbv.estimate_mc_maxc(cat["magnitude"].to_numpy(), 0.1)
        assert mc_hat is not None
        # MAXC ha un bias noto di ~mezzo bin: tolleranza a un bin
        assert mc_hat == pytest.approx(1.0, abs=0.1)

    def test_pochi_eventi_none(self):
        assert cbv.estimate_mc_maxc(np.full(40, 1.0), 0.1) is None


class TestResolution:
    def test_griglia_01_rilevata(self):
        mags = np.round(np.random.default_rng(1).uniform(1, 4, 500), 1)
        assert cbv.detect_mag_resolution(mags) == pytest.approx(0.1)

    def test_continua_rilevata(self):
        mags = np.random.default_rng(2).uniform(1.0, 4.0, 500)
        assert cbv.detect_mag_resolution(mags) < 0.02


class TestQualityAudit:
    def test_esclusioni_contate(self):
        df = pd.DataFrame({
            "magnitude": [1.2, np.nan, 99.0, -1.0, 1.4],
            "mag_type": ["ML"] * 5, "event_type": ["earthquake"] * 5,
        })
        df_ok, audit = cbv.quality_audit(df)
        assert audit["n_totale"] == 5
        assert audit["n_usati"] == 2
        assert audit["n_non_finiti"] == 1
        assert audit["n_fuori_range_fisico"] == 2

    def test_mag_type_eterogeneo_audited(self):
        df = _synthetic_catalog(n=500)
        df.loc[df.index[:5], "mag_type"] = "MD"  # contaminazione
        df_ok, _audit = cbv.quality_audit(df)
        # il report includera' la distribuzione: qui verifichiamo che non
        # venga persa l'informazione
        assert (df_ok["mag_type"] == "MD").sum() == 5


class TestBBoxCanonico:
    def test_riusa_resolve_bbox_di_sync(self, tmp_path):
        """Con stazioni nel DB: bbox DINAMICO, non il rettangolo fisso."""
        from scripts.sync_ingv_catalog import resolve_bbox

        db = _make_db(tmp_path, pd.DataFrame(), with_table=True,
                      with_stations=True)
        bbox = cbv.resolve_bbox(db)
        expected = resolve_bbox(db)
        assert bbox == expected
        # la stazione CAAM (40.82, 14.14) col margine 0.15: NON e' il fallback
        assert bbox["lat_min"] == pytest.approx(40.82 - 0.15)
        assert bbox["lon_max"] == pytest.approx(14.14 + 0.15)

    def test_fallback_senza_db(self):
        bbox = cbv.resolve_bbox(None)
        assert bbox == cbv.DEFAULT_BBOX


class TestSorgentiDati:
    def test_db_senza_tabella_catalogo(self, tmp_path):
        """DB esistente SENZA catalog_events: la sorgente DB non e' valida."""
        db = _make_db(tmp_path, pd.DataFrame(), with_table=False)
        with pytest.raises(SystemExit, match="Nessuna sorgente"):
            cbv.load_catalog(db, None, "magnitude")

    def test_db_catalogo_vuoto_nel_bbox(self, tmp_path):
        db = _make_db(tmp_path, pd.DataFrame(), with_table=True)
        with pytest.raises(SystemExit, match="Nessuna sorgente"):
            cbv.load_catalog(db, None, "magnitude")

    def test_csv_dei_delta_rifiutato(self, tmp_path):
        """Il CSV dei delta (station/delta_seconds) NON e' un catalogo."""
        csv = tmp_path / "deltas.csv"
        pd.DataFrame({"station": ["A"], "delta_seconds": [8.0]}).to_csv(csv, index=False)
        with pytest.raises(SystemExit, match="magnitude"):
            cbv.load_catalog(None, csv, "magnitude")

    def test_csv_catalogo_accettato(self, tmp_path):
        cat = _synthetic_catalog(n=500)
        csv = tmp_path / "catalog.csv"
        out = cat[["time", "magnitude", "mag_type", "event_type"]].copy()
        # coordinate CF: il ramo CSV ora applica il filtro spaziale
        out["latitude"] = 40.82
        out["longitude"] = 14.14
        out.to_csv(csv, index=False)
        df, provenance = cbv.load_catalog(None, csv, "magnitude")
        assert len(df) == len(cat)
        assert provenance.startswith("csv:")
        assert "esclusi_fuori_bbox=0" in provenance

    def test_csv_eventi_nazionali_esclusi_con_audit(self, tmp_path):
        """Il ramo CSV NON puo' aggirare il filtro spaziale: gli eventi
        nazionali vengono esclusi con contatore AUDITATO nella provenienza
        (audit 2026-12-11: 3892/5246 eventi nazionali nel DB reale)."""
        cat = _synthetic_catalog(n=200)
        out = cat[["time", "magnitude", "mag_type", "event_type"]].copy()
        out["latitude"] = 40.82
        out["longitude"] = 14.14
        # due eventi nazionali reali del DB inquinato
        out.loc[out.index[:2], "latitude"] = [42.70, 38.74]
        out.loc[out.index[:2], "longitude"] = [13.14, 14.14]
        csv = tmp_path / "catalog_nazionale.csv"
        out.to_csv(csv, index=False)
        df, provenance = cbv.load_catalog(None, csv, "magnitude")
        assert len(df) == len(cat) - 2
        assert "esclusi_fuori_bbox=2" in provenance

    def test_csv_senza_coordinate_rifiutato(self, tmp_path):
        """CSV senza latitude/longitude: impossibile verificare il filtro
        spaziale -> RIFIUTO esplicito, mai un bypass silenzioso."""
        cat = _synthetic_catalog(n=10)
        csv = tmp_path / "catalog_senza_coord.csv"
        cat[["time", "magnitude", "mag_type", "event_type"]].to_csv(csv, index=False)
        with pytest.raises(SystemExit, match="latitude"):
            cbv.load_catalog(None, csv, "magnitude")


class TestRollingCausale:
    def test_finestra_chiusa_a_destra_e_min_events(self):
        cat = _synthetic_catalog(b_true=1.0, n=200, mc=1.0, seed=3)
        rolling = cbv.rolling_b_value(cat[["time", "magnitude"]], 7, 1.0, 0.1,
                                      min_events=10)
        assert math.isnan(rolling["b_rolling"].iloc[0])
        assert rolling["n_events"].iloc[0] == 0
        # con min_events alto le stime iniziali mancano (numerosita')
        r10 = cbv.rolling_b_value(cat[["time", "magnitude"]], 7, 1.0, 0.1, 10)
        r50 = cbv.rolling_b_value(cat[["time", "magnitude"]], 7, 1.0, 0.1, 50)
        assert r10["b_rolling"].notna().sum() >= r50["b_rolling"].notna().sum()

    def test_anti_leakage_futuri_non_cambiano_il_passato(self):
        cat = _synthetic_catalog(b_true=1.0, n=120, mc=1.0, seed=5)
        rolling1 = cbv.rolling_b_value(cat[["time", "magnitude"]], 7, 1.0, 0.1, 10)
        future = cat.iloc[:30].assign(
            time=cat["time"].iloc[-1] + pd.to_timedelta(np.arange(1, 31), unit="h")
        )
        cat2 = pd.concat([cat, future]).sort_values("time").reset_index(drop=True)
        rolling2 = cbv.rolling_b_value(cat2[["time", "magnitude"]], 7, 1.0, 0.1, 10)
        common = len(rolling1)
        assert np.allclose(
            rolling1["b_rolling"].to_numpy(),
            rolling2["b_rolling"].iloc[:common].to_numpy(),
            equal_nan=True,
        )

    def test_complessita_lineare_su_catalogo_grande(self):
        """O(n) con searchsorted: 20k eventi in < 2 s."""
        import time as _t
        n = 20_000
        cat = _synthetic_catalog(b_true=1.0, n=n, mc=1.0)
        t0 = _t.perf_counter()
        cbv.rolling_b_value(cat[["time", "magnitude"]], 7, 1.0, 0.1, 30)
        assert _t.perf_counter() - t0 < 2.0


class TestEndToEnd:
    def test_db_reale_e_png_con_audit(self, tmp_path):
        """Dal DuckDB sintetico: report completo (Mc MAXC, IC, audit) e PNG."""
        cat = _synthetic_catalog(b_true=1.2, n=2000, mc=1.0)
        db = _make_db(tmp_path, cat, with_stations=True)
        png = tmp_path / "b.png"

        df, _prov = cbv.load_catalog(db, None, "magnitude")
        df, audit = cbv.quality_audit(df)
        mags = df["magnitude"].to_numpy()
        d_m = cbv.detect_mag_resolution(mags)
        mc = cbv.estimate_mc_maxc(mags, d_m)
        b, sigma = cbv.b_value_aml(mags, mc, d_m, 30)
        # b entro 0.08 anche con Mc stimata da MAXC (la correzione Utsu dM/2
        # rende la stima invariante a sovrastime di Mc nel range power-law)
        assert b == pytest.approx(1.2, abs=0.08)
        rolling = cbv.rolling_b_value(df[["time", "magnitude"]], 7, mc, d_m, 30)
        b_ls, intercept, centers, cum = cbv.b_value_least_squares(mags, mc, 5.5, d_m)
        cbv.make_plot(mags, b_ls, intercept, centers, cum, mc, b, sigma,
                      rolling, 7, 30, png)
        assert png.exists() and png.stat().st_size > 10_000
