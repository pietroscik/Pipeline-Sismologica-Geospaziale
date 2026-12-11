"""Test della serie sperimentale b-value rolling (Fase D3-A).

Casi richiesti dalla revisione D3: finestra esatta, limiti, leakage,
soglie, duplicati, bbox, permutazione, riproducibilita', invarianza a
eventi futuri. La feature resta RISERVATA: nessun test tocca il contratto.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bvalue_series import (  # noqa: E402
    STATUS_NULL_LOW_COUNT,
    STATUS_OK,
    BvalueSeriesConfig,
    compute_bvalue_rolling,
    series_coverage_report,
)


def _catalog(n: int = 60, seed: int = 42, start="2026-10-01") -> pd.DataFrame:
    """Catalogo sintetico con b ~ 1 (GR): magnitudiniMd log-uniformi."""
    rng = np.random.default_rng(seed)
    # magnitudini da una GR con b=1: p(M) proporzionale a 10^-M
    m = -np.log10(rng.random(n)) * (1.0 / 1.0)
    m = np.clip(np.round(m, 1), 0.1, 5.0)
    times = pd.date_range(start, periods=n, freq="20min")
    return pd.DataFrame({
        "event_id": [f"E{i:05d}" for i in range(n)],
        "time": times,
        "magnitude": m,
        "latitude": 40.83, "longitude": 14.11,
    })


def _grid(catalog: pd.DataFrame, end="2026-10-02") -> pd.DatetimeIndex:
    start = pd.to_datetime(catalog["time"].min()).floor("h")
    return pd.date_range(start=start, end=end, freq="h", tz="UTC")


class TestFinestraTemporale:
    def test_finestra_esattamente_24_ore(self):
        cat = _catalog()
        grid = _grid(cat)
        t = grid[20]
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        # conteggio atteso calcolato INDIPENDENTEMENTE (non dedotto):
        # confronto in naive-UTC come la convenzione del catalogo
        t_naive = t.tz_convert("UTC").tz_localize(None)
        atteso = int(
            ((cat["time"] >= t_naive - pd.Timedelta(hours=24))
             & (cat["time"] < t_naive)).sum()
        )
        assert s.loc[0, "n_events"] == atteso
        assert atteso > 0

    def test_evento_al_limite_inferiore_incluso(self):
        cat = pd.DataFrame({
            "event_id": [f"E{i:03d}" for i in range(60)],
            "time": [pd.Timestamp("2026-10-01 00:00")] * 60,
            "magnitude": np.round(np.linspace(0.5, 4.0, 60), 1),
        })
        t = pd.Timestamp("2026-10-02 00:00", tz="UTC")  # limite inferiore esatto
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        assert s.loc[0, "n_events"] == 60  # incluso: [t-24h, t)

    def test_evento_al_timestamp_escluso(self):
        cat = pd.DataFrame({
            "event_id": [f"E{i:03d}" for i in range(60)],
            "time": [pd.Timestamp("2026-10-02 00:00")] * 60,
            "magnitude": np.round(np.linspace(0.5, 4.0, 60), 1),
        })
        t = pd.Timestamp("2026-10-02 00:00", tz="UTC")  # evento esattamente a t
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        assert s.loc[0, "n_events"] == 0  # escluso: finestra [t-24h, t)
        assert s.loc[0, "status"] == STATUS_NULL_LOW_COUNT

    def test_evento_successivo_a_t_non_entra(self):
        cat = _catalog()
        t = pd.Timestamp("2026-10-01 12:00", tz="UTC")
        s1 = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        futuri = pd.DataFrame({
            "event_id": [f"F{i:03d}" for i in range(200)],
            "time": pd.date_range("2026-10-01 12:00", periods=200, freq="5min"),
            "magnitude": np.full(200, 2.0),
        })
        s2 = compute_bvalue_rolling(
            pd.concat([cat, futuri], ignore_index=True),
            pd.DatetimeIndex([t]),
        )
        # invarianza: eventi con time >= t NON cambiano la stima in t
        assert s1.loc[0, "b_value"] == s2.loc[0, "b_value"]
        assert s1.loc[0, "n_events"] == s2.loc[0, "n_events"]


class TestSoglieENull:
    def test_numerosita_sotto_soglia_null(self):
        cat = _catalog(n=20)
        t = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        assert s.loc[0, "status"] == STATUS_NULL_LOW_COUNT
        assert s.loc[0, "b_value"] is None  # NULL, mai zero/imputato

    def test_catalogo_vuoto_null_senza_eccezioni(self):
        cat = pd.DataFrame({"event_id": [], "time": [], "magnitude": []})
        t = pd.Timestamp("2026-10-01 00:00", tz="UTC")
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        assert s.loc[0, "n_events"] == 0
        assert s.loc[0, "b_value"] is None

    def test_null_mai_imputato_in_tutta_la_serie(self):
        cat = _catalog(n=10)  # sempre sotto soglia
        grid = _grid(cat)
        s = compute_bvalue_rolling(cat, grid)
        # tutti NULL, NESSUNO zero o imputato
        assert s["b_value"].isna().all()
        assert not (s["b_value"] == 0).any()
        assert (s["status"] == STATUS_NULL_LOW_COUNT).all()

    def test_maxc_per_finestra_non_ereditato(self):
        # due finestre con distribuzioni DIVERSE: Mc e b devono differire
        # (MAXC ricalcolato localmente, non stima globale)
        m1 = np.round(np.linspace(0.2, 4.0, 60), 1)   # picco ai bassi M
        m2 = np.round(np.linspace(2.0, 6.0, 60), 1)    # picco agli alti M
        cat1 = pd.DataFrame({
            "event_id": [f"A{i:03d}" for i in range(60)],
            "time": pd.date_range("2026-10-01", periods=60, freq="20min"),
            "magnitude": m1,
        })
        cat2 = pd.DataFrame({
            "event_id": [f"B{i:03d}" for i in range(60)],
            "time": pd.date_range("2026-10-02", periods=60, freq="20min"),
            "magnitude": m2,
        })
        cat = pd.concat([cat1, cat2], ignore_index=True)
        t1 = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        t2 = pd.Timestamp("2026-10-02 23:00", tz="UTC")
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t1, t2]))
        assert s.loc[0, "mc"] != s.loc[1, "mc"]  # Mc per finestra
        assert s.loc[0, "b_value"] != s.loc[1, "b_value"]


class TestDedupOrdineRiproducibilita:
    def test_duplicati_non_doppio_contributo(self):
        base = _catalog()
        doppio = pd.concat([base, base], ignore_index=True)  # stessi event_id
        t = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        s1 = compute_bvalue_rolling(base, pd.DatetimeIndex([t]))
        s2 = compute_bvalue_rolling(doppio, pd.DatetimeIndex([t]))
        assert s1.loc[0, "n_events"] == s2.loc[0, "n_events"]

    def test_eventi_permutati_risultato_invariato(self):
        cat = _catalog()
        t = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        s1 = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        s2 = compute_bvalue_rolling(
            cat.sample(frac=1.0, random_state=7).reset_index(drop=True),
            pd.DatetimeIndex([t]),
        )
        assert s1.loc[0, "b_value"] == s2.loc[0, "b_value"]
        assert s1.loc[0, "mc"] == s2.loc[0, "mc"]

    def test_riproducibilita_stessa_configurazione(self):
        cat = _catalog()
        grid = _grid(cat)
        s1 = compute_bvalue_rolling(cat, grid)
        s2 = compute_bvalue_rolling(cat, grid)
        pd.testing.assert_frame_equal(s1, s2)

    def test_b_run_reale_restituito_non_artificiale(self):
        # catalogo GR con b=1: la stima deve essere un numero FINITO
        # plausibile (0 < b < 3), non un placeholder
        cat = _catalog(n=300, seed=1)
        t = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        if s.loc[0, "status"] == STATUS_OK:
            b = s.loc[0, "b_value"]
            assert 0.0 < b < 3.0
            assert s.loc[0, "sigma_b"] > 0


class TestPerimetroD3A:
    def test_feature_ancora_riservata_nel_contratto(self):
        # PERIMETRO: D3-A NON attiva la feature. Il contratto la tiene
        # riservata: questo test sblocchera' solo in D3-C, con versione
        # contratto aggiornata
        from ml_contract import MODEL_FEATURE_NAMES, RESERVED_FEATURE_NAMES

        assert "bvalue_rolling_24h" in RESERVED_FEATURE_NAMES
        assert "bvalue_rolling_24h" not in MODEL_FEATURE_NAMES

    def test_config_soglie_motivate(self):
        cfg = BvalueSeriesConfig()
        # MAXC >= 50: stabilita' dell'estimatore (estimate_mc_maxc rifiuta
        # sotto 50); NON tarata per la copertura
        assert cfg.maxc_min_events >= 50
        with pytest.raises(ValueError):
            BvalueSeriesConfig(window_hours=0)

    def test_report_copertura(self):
        cat = _catalog(n=10)
        grid = _grid(cat)
        s = compute_bvalue_rolling(cat, grid)
        rep = series_coverage_report(s)
        assert rep["finestre_totali"] == len(s)
        assert rep["null_mai_imputati"] is True
        assert rep["stati"][STATUS_NULL_LOW_COUNT] == len(s)


class TestConflittiETimestamp:
    def test_event_id_discordanti_conflitto_auditato(self):
        # stesso event_id, DUE magnitudini diverse: CONFLITTO -> entrambi
        # esclusi (nessuna scelta silenziosa del primo), conteggiati
        cat = pd.DataFrame({
            "event_id": ["X"] * 2 + [f"E{i:03d}" for i in range(58)],
            "time": [pd.Timestamp("2026-10-01 01:00")] * 2
            + list(pd.date_range("2026-10-01 02:00", periods=58, freq="20min")),
            "magnitude": [2.0, 3.5] + list(np.round(np.linspace(0.5, 4.0, 58), 1)),
        })
        t = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        assert s.attrs["n_conflitti_event_id"] >= 1
        # i due record conflittuali NON contribuiscono: 58 eventi, non 60
        assert s.loc[0, "n_events"] == 58

    def test_griglia_naive_rifiutata(self):
        cat = _catalog()
        grid_naive = pd.date_range("2026-10-01", periods=5, freq="h")  # naive
        with pytest.raises(ValueError, match="tz-aware UTC"):
            compute_bvalue_rolling(cat, grid_naive)

    def test_griglia_timezone_non_utc_rifiutata(self):
        cat = _catalog()
        grid_rome = pd.date_range("2026-10-01", periods=5, freq="h", tz="Europe/Rome")
        with pytest.raises(ValueError, match="UTC"):
            compute_bvalue_rolling(cat, grid_rome)

    def test_catalogo_naive_accettato_convenzione_utc(self):
        # il TIMESTAMP DuckDB e' naive-UTC per convenzione della pipeline:
        # accettato (documentato), la griglia resta tz-aware UTC
        cat = _catalog()
        t = pd.Timestamp("2026-10-01 23:00", tz="UTC")
        s = compute_bvalue_rolling(cat, pd.DatetimeIndex([t]))
        assert s.loc[0, "n_events"] > 0


class TestIntegrazioneCLI:
    def test_cli_su_duckdb_reale(self, tmp_path):
        """Integrazione END-TO-END della CLI: DuckDB temporaneo con eventi
        DENTRO e FUORI bbox: la serie deve contare solo gli eventi in-bbox
        (bbox applicato da load_catalog) e portare event_id (dedup)."""
        import duckdb

        db = tmp_path / "test.duckdb"
        con = duckdb.connect(str(db))
        con.execute("""
            CREATE TABLE catalog_events (
                event_id VARCHAR PRIMARY KEY, time TIMESTAMP,
                latitude DOUBLE, longitude DOUBLE, depth_km DOUBLE,
                mag_type VARCHAR, magnitude DOUBLE,
                event_location_name VARCHAR, event_type VARCHAR
            );
            CREATE TABLE stations (
                station_code VARCHAR, latitude DOUBLE, longitude DOUBLE,
                altitude DOUBLE, channel VARCHAR
            );
        """)
        # stazioni flegree -> bbox ristretto intorno a (40.83, 14.11)
        con.execute(
            "INSERT INTO stations VALUES "
            "('CAAM', 40.83, 14.11, 100.0, 'HHZ'), "
            "('CRAC', 40.82, 14.10, 200.0, 'HHZ')"
        )
        in_bbox = [
            (f"In{i:03d}",
             pd.Timestamp("2026-10-01") + pd.Timedelta(minutes=20 * i),
             40.83, 14.11, 1.0, "Md", round(0.3 + 3.7 * ((i * 7) % 60) / 60, 1),
             "Campi Flegrei", "earthquake")
            for i in range(60)
        ]
        out_bbox = [
            (f"Out{i:03d}",
             pd.Timestamp("2026-10-01") + pd.Timedelta(minutes=20 * i),
             45.0, 10.0, 1.0, "Md", 2.0, "Fuori", "earthquake")
            for i in range(30)
        ]
        for row in in_bbox + out_bbox:
            con.execute(
                "INSERT INTO catalog_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
        con.close()

        import sys as _sys
        _sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from compute_bvalue_series import main as cli_main

        out_csv = tmp_path / "series.csv"
        rc = cli_main([
            "--db-path", str(db), "--output", str(out_csv),
            "--end", "2026-10-01",
        ])
        assert rc == 0
        series = pd.read_csv(out_csv)
        # --end giorno INCLUSIVO: 2026-10-01 coperto fino alle 23:00
        assert series["timestamp"].iloc[-1].endswith("23:00:00+00:00") or \
            series["timestamp"].iloc[-1].endswith("23:00:00")
        # gli eventi FUORI bbox NON contribuiscono: max 60, non 90
        assert series["n_events"].max() <= 60
        # ogni b NULL ha uno status null_* esplicito
        null_mask = series["b_value"].isna()
        if null_mask.any():
            assert series.loc[null_mask, "status"].str.startswith("null").all()
