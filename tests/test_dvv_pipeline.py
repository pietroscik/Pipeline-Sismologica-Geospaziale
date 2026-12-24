"""
Test della suite dv/v (interferometria del rumore sismico ambientale).

Principio chiave verificato: ZERO DATA LEAKAGE. Ogni stack, riferimento e
normalizzazione deve essere strettamente causale (il valore al giorno t non
dipende MAI da dati o statistiche su t' > t, ne' da parametri stimati fuori
dalla finestra di calibrazione is_baseline).

Test veloci (< 5 s), senza rete, su dati sintetici.
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.interferometry.dvv import (  # noqa: E402
    EPS_GRID,
    compute_network_dvv,
    stretch_dvv,
)
from scripts.run_dvv_pipeline import save_dvv_tables  # noqa: E402
from scripts.sync_ingv_catalog import upsert_catalog  # noqa: E402

FS = 20.0
MAX_LAG = 25.0
LAGS = np.arange(-int(MAX_LAG * FS), int(MAX_LAG * FS) + 1) / FS


def _synthetic_ccf(seed: int = 0, dvv_pct: float = 0.0) -> np.ndarray:
    """CCF sintetica: pacchetto in coda [8, 20] s, dilatabile a piacere."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(MAX_LAG * FS) + 1) / FS  # 501 campioni = len(LAGS)
    env = np.exp(-((t - 14.0) ** 2) / 18.0)  # coda tardiva centrata a 14 s
    carrier = np.sin(2 * np.pi * 1.2 * t)
    sig = env * carrier
    # lags da -25 a +25: simmetrica, coda su entrambi i lati
    full = np.concatenate([sig[::-1], sig[1:]])
    if dvv_pct != 0.0:
        d = -dvv_pct / 100.0  # dilatazione temporale (dv/v<0 = tempi allungati)
        # Dilatazione centrata su lag=0 (centro della CCF simmetrica)
        center = len(full) // 2
        idx = (np.arange(len(full)) - center) * (1.0 + d) + center
        full = np.interp(idx, np.arange(len(full)), full)
    return (full + rng.normal(0, 0.002, full.shape)).astype(np.float32)


class TestStretchDvv:
    def test_recupero_stretching_noto(self):
        """dv/v = -0.25% (dilatazione +0.25%): lo stretching lo recupera."""
        ref = _synthetic_ccf(seed=1)
        cur = _synthetic_ccf(seed=2, dvv_pct=-0.25)
        dvv, cc = stretch_dvv(ref, cur, LAGS, coda_min=8.0, coda_max=20.0)
        assert dvv == pytest.approx(-0.25, abs=0.01)
        assert cc > 0.99

    def test_traccia_identica_dvv_zero(self):
        ref = _synthetic_ccf(seed=1)
        dvv, cc = stretch_dvv(ref, ref.copy(), LAGS, 8.0, 20.0)
        assert dvv == pytest.approx(0.0, abs=1e-6)
        assert cc > 0.999


def _make_ccf_matrix(n_days: int, n_pairs: int = 2, seed: int = 0) -> np.ndarray:
    """Matrice CCF (n_days, n_pairs, n_lags) con piccola deriva + rumore."""
    rng = np.random.default_rng(seed)
    base = _synthetic_ccf(seed=seed)
    ccf = np.empty((n_days, n_pairs, len(LAGS)), dtype=np.float32)
    for i in range(n_days):
        drift = 1.0 + 0.0005 * i  # deriva lenta di velocita'
        for p in range(n_pairs):
            idx = np.arange(len(base)) * drift
            ccf[i, p] = np.interp(idx, np.arange(len(base)), base) + rng.normal(
                0, 0.005, len(base)
            ).astype(np.float32)
    return ccf


class TestCausality:
    """Anti-data-leakage: i dati del FUTURO non devono cambiare il passato."""

    N_DAYS = 150
    CUT = 120  # da qui in poi i dati cambiano drasticamente

    def _net(self, ccf):
        days = pd.date_range("2026-06-01", periods=self.N_DAYS, freq="D")
        days_str = days.strftime("%Y%m%d").to_numpy().astype(str)
        df_net, _df_pairs = compute_network_dvv(
            days_str, ccf, [("A", "B"), ("C", "D")], LAGS,
            coda_min=8.0, coda_max=20.0,
            baseline_days=90, use_static_baseline=True,
        )
        return df_net

    def test_baseline_statica_strettamente_causale(self):
        ccf = _make_ccf_matrix(self.N_DAYS)
        df_before = self._net(ccf)

        # Alterazione drastica dal giorno CUT in poi
        ccf_after = ccf.copy()
        ccf_after[self.CUT :] = ccf_after[self.CUT :] * 3.0 - 0.5
        df_after = self._net(ccf_after)

        before = df_before.iloc[: self.CUT]
        after = df_after.iloc[: self.CUT]
        for col in ("dv_v_med", "dv_v_zscore", "dv_v_grad_5d"):
            # Identici AL BIT fino al giorno CUT-1 (stack 5 giorni incluso,
            # quindi i giorni <= CUT-1 non vedono MAI i dati alterati)
            assert np.allclose(
                before[col].to_numpy(), after[col].to_numpy(),
                equal_nan=True, rtol=0, atol=0,
            ), f"leakage su {col}"

    def test_baseline_mobile_strettamente_causale(self):
        ccf = _make_ccf_matrix(self.N_DAYS, seed=3)
        days = pd.date_range("2026-06-01", periods=self.N_DAYS, freq="D")
        days_str = days.strftime("%Y%m%d").to_numpy().astype(str)

        def net(m):
            df_net, _ = compute_network_dvv(
                days_str, m, [("A", "B"), ("C", "D")], LAGS,
                coda_min=8.0, coda_max=20.0,
                baseline_days=90, use_static_baseline=False,
            )
            return df_net

        df_before = net(ccf)
        ccf_after = ccf.copy()
        ccf_after[self.CUT :] *= -1.5
        df_after = net(ccf_after)

        before = df_before.iloc[: self.CUT - 4]  # stack_days=5 incluso
        after = df_after.iloc[: self.CUT - 4]
        for col in ("dv_v_med", "dv_v_zscore"):
            assert np.allclose(
                before[col].to_numpy(), after[col].to_numpy(),
                equal_nan=True, rtol=0, atol=0,
            ), f"leakage (baseline mobile) su {col}"

    def test_zscore_usa_solo_finestra_baseline(self):
        """mu_base/sd_base esclusivamente dalle righe is_baseline."""
        ccf = _make_ccf_matrix(self.N_DAYS)
        df = self._net(ccf)
        base_vals = df.loc[df["is_baseline"], "dv_v_med"].dropna()
        mu, sd = float(base_vals.mean()), float(base_vals.std(ddof=0))
        expected = (df["dv_v_med"] - mu) / max(sd, 1e-6)
        assert np.allclose(
            df["dv_v_zscore"].to_numpy(), expected.to_numpy(),
            equal_nan=True, rtol=1e-12,
        )
        # La z-score e' definita e non degenere fuori dal baseline
        post = df.loc[~df["is_baseline"], "dv_v_zscore"].dropna()
        assert len(post) > 0 and post.abs().max() > 0


class TestDuckDbIdempotenza:
    """Due esecuzioni consecutive: nessuna riga duplicata."""

    def test_dvv_tabelle_idempotenti(self, tmp_path):
        from scripts.run_dvv_pipeline import save_dvv_tables

        df_net = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-11-01", "2026-11-02"]),
                "is_baseline": [True, False],
                "dv_v_med": [-0.1, 0.2], "dv_v_q25": [-0.2, 0.1],
                "dv_v_q75": [0.0, 0.3], "dv_v_iqr": [0.2, 0.2],
                "cc_med": [0.8, 0.7], "n_pairs": [6, 5],
                "dv_v_grad_5d": [np.nan, 0.06], "dv_v_zscore": [0.0, 1.5],
            }
        )
        df_pairs = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-11-01", "2026-11-01"]),
                "pair": ["A-B", "C-D"],
                "dv_v": [-0.1, 0.05], "cc": [0.8, 0.75],
            }
        )
        db = tmp_path / "test.duckdb"
        save_dvv_tables(db, df_net, df_pairs)
        save_dvv_tables(db, df_net, df_pairs)  # seconda esecuzione

        con = duckdb.connect(str(db), read_only=True)
        n_daily = con.execute("SELECT count(*) FROM subsurface_dvv_daily").fetchone()[0]
        n_pairs = con.execute("SELECT count(*) FROM subsurface_dvv_pairs").fetchone()[0]
        con.close()
        assert n_daily == 2
        assert n_pairs == 2

    def test_upsert_catalogo_idempotente(self, tmp_path):
        """INSERT deduplicato: stesso event_id e/o evento prossimo."""
        db = tmp_path / "test.duckdb"
        con = duckdb.connect(str(db))
        con.execute(
            """
            CREATE TABLE catalog_events (
                event_id VARCHAR PRIMARY KEY, time TIMESTAMP,
                latitude DOUBLE, longitude DOUBLE, depth_km DOUBLE,
                mag_type VARCHAR, magnitude DOUBLE,
                event_location_name VARCHAR, event_type VARCHAR
            );
            """
        )
        df = pd.DataFrame(
            {
                "event_id": ["EV1", "EV2"],
                "time": pd.to_datetime(["2026-11-01T00:00:00", "2026-11-02T00:00:00"]),
                "latitude": [40.82, 40.83], "longitude": [14.14, 14.15],
                "depth_km": [2.0, 3.0], "mag_type": ["ML", "ML"],
                "magnitude": [4.0, 2.5],
                "event_location_name": ["CF", "CF"], "event_type": ["earthquake"] * 2,
            }
        )
        assert upsert_catalog(con, df) == 2
        assert upsert_catalog(con, df) == 0  # riletto: tutto duplicato

        # Stesso evento, id diverso: vicino nel tempo (1s) e in magnitudo
        df_near = df.copy()
        df_near["event_id"] = ["EV1BIS", "EV2BIS"]
        df_near["time"] = df_near["time"] + pd.Timedelta(seconds=1)
        assert upsert_catalog(con, df_near) == 0  # prossimita' -> saltato

        # Evento realmente nuovo: inserito
        df_new = df.copy()
        df_new["event_id"] = ["EV3", "EV4"]
        df_new["time"] = df_new["time"] + pd.Timedelta(days=30)
        assert upsert_catalog(con, df_new) == 2

        n = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
        con.close()
        assert n == 4


class TestPreprocessing:
    def test_spettri_whitened_1bit(self, tmp_path):
        """Il preprocessing produce spettri complex64 whitened entro la banda."""
        obspy = pytest.importorskip("obspy")
        from src.interferometry.dvv import stream_to_daily_spectra

        fs = 100.0
        n = int(86400 * fs)
        t = np.arange(n) / fs
        rng = np.random.default_rng(0)
        data = rng.normal(0, 1, n) + 5.0 * np.sin(2 * np.pi * 1.0 * t)
        tr = obspy.Trace(
            data=data.astype(np.float32),
            header={"network": "IV", "station": "CAAM", "channel": "HHZ",
                    "sampling_rate": fs,
                    "starttime": obspy.UTCDateTime(2026, 11, 1)},
        )
        path = tmp_path / "20261101T000000_IV_CAAM_HHZ.mseed"
        tr.write(str(path), format="MSEED")

        out = stream_to_daily_spectra(path, fmin=0.5, fmax=2.0)
        assert out is not None
        spectra, valid = out
        assert spectra.dtype == np.complex64
        assert spectra.shape[0] == int(valid.sum()) >= 12
        # Whitening: energia fuori banda azzerata
        freqs = np.fft.rfftfreq(2 * (spectra.shape[1] - 1), d=1.0 / 20.0)
        out_band = (freqs < 0.4) | (freqs > 2.1)
        assert float(np.abs(spectra[:, out_band]).max()) == 0.0


class TestUpdateMlView:
    def test_update_ml_view_materialized_no_correlated_join(self, tmp_path):
        """update_ml_view deve creare la vista estesa senza errore DuckDB
        'Non-inner join on correlated columns not supported' (fix: _keyed
        AS MATERIALIZED prima del LEFT JOIN)."""
        from scripts.run_dvv_pipeline import update_ml_view

        db_path = tmp_path / "test.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("""
            CREATE TABLE subsurface_dvv_daily (
                date DATE, dv_v_med DOUBLE, dv_v_iqr DOUBLE,
                dv_v_grad_5d DOUBLE, dv_v_zscore DOUBLE,
                cc_med DOUBLE, n_pairs INTEGER, is_baseline BOOLEAN
            )
        """)
        con.execute("""
            CREATE VIEW ml_features_ready_view AS
            SELECT TIMESTAMP '2026-12-14 01:00:00' AS timestamp, 1 AS target
        """)
        con.execute("INSERT INTO subsurface_dvv_daily VALUES ('2026-12-13', -0.5, 0.1, 0.01, -1.0, 0.9, 6, true)")
        con.close()

        update_ml_view(db_path)

        con = duckdb.connect(str(db_path), read_only=True)
        cols = [r[0] for r in con.execute("DESCRIBE ml_features_ready_view").fetchall()]
        assert "dv_v_med" in cols
        row = con.execute("SELECT dv_v_med FROM ml_features_ready_view").fetchone()
        assert row is not None and row[0] == -0.5
        con.close()

    def test_update_ml_view_left_join_null_e_shift(self, tmp_path):
        """LEFT JOIN: riga senza corrispondenza in subsurface_dvv_daily -> NULL;
        shift causale di 1 giorno; cardinalita' preservata (no moltiplicazione)."""
        from scripts.run_dvv_pipeline import update_ml_view

        db_path = tmp_path / "test2.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("""
            CREATE TABLE subsurface_dvv_daily (
                date DATE, dv_v_med DOUBLE, dv_v_iqr DOUBLE,
                dv_v_grad_5d DOUBLE, dv_v_zscore DOUBLE,
                cc_med DOUBLE, n_pairs INTEGER, is_baseline BOOLEAN
            )
        """)
        con.execute("""
            CREATE VIEW ml_features_ready_view AS
            SELECT * FROM (VALUES
                (TIMESTAMP '2026-12-14 01:00:00', 1),
                (TIMESTAMP '2026-12-15 01:00:00', 2),
                (TIMESTAMP '2026-12-16 01:00:00', 3)
            ) AS t(timestamp, target)
        """)
        con.execute("""
            INSERT INTO subsurface_dvv_daily VALUES
            ('2026-12-13', -0.5, 0.1, 0.01, -1.0, 0.9, 6, true),
            ('2026-12-14', -0.7, 0.2, 0.02, -2.0, 0.8, 6, false)
        """)
        con.close()

        update_ml_view(db_path)

        con = duckdb.connect(str(db_path), read_only=True)
        rows = con.execute(
            "SELECT timestamp, target, dv_v_med FROM ml_features_ready_view ORDER BY timestamp"
        ).fetchall()
        assert len(rows) == 3
        assert rows[0][2] == -0.5
        assert rows[1][2] == -0.7
        assert rows[2][2] is None
        con.close()

    def test_update_ml_view_non_bloccante_su_errore(self, tmp_path, monkeypatch):
        """Se la query di estensione vista fallisce (es. bug DuckDB join),
        update_ml_view logga warning e NON solleva: la pipeline prosegue."""
        import duckdb as _duckdb
        from scripts.run_dvv_pipeline import update_ml_view

        db_path = tmp_path / "test3.duckdb"
        con = _duckdb.connect(str(db_path))
        con.execute("""
            CREATE TABLE subsurface_dvv_daily (
                date DATE, dv_v_med DOUBLE, dv_v_iqr DOUBLE,
                dv_v_grad_5d DOUBLE, dv_v_zscore DOUBLE,
                cc_med DOUBLE, n_pairs INTEGER, is_baseline BOOLEAN
            )
        """)
        con.execute("""
            CREATE VIEW ml_features_ready_view AS
            SELECT TIMESTAMP '2026-12-14 01:00:00' AS timestamp, 1 AS target
        """)
        con.close()

        orig_execute = _duckdb.DuckDBPyConnection.execute
        def boom(self, sql, *a, **kw):
            if "CREATE OR REPLACE VIEW ml_features_ready_view AS" in sql and "LEFT JOIN" in sql:
                raise _duckdb.NotImplementedException("Non-inner join on correlated columns not supported")
            return orig_execute(self, sql, *a, **kw)
        monkeypatch.setattr(_duckdb.DuckDBPyConnection, "execute", boom)

        update_ml_view(db_path)

    def test_ccf_day_discovery_flat_e_nested(self, tmp_path, monkeypatch):
        """Regressione: un file .mseed flat nella root della waveform dir non
        deve impedire la scoperta dei giorni nelle sottocartelle per stazione."""
        from src.interferometry import dvv as dvv_mod

        sta_a, sta_b = dvv_mod.PAIRS[0]
        net, chan = dvv_mod.NET, dvv_mod.CHAN

        flat = tmp_path / f"20261201T000000_{net}_{sta_a}_{chan}.mseed"
        flat.write_bytes(b"")
        for day in ("20261201", "20261202"):
            for sta in (sta_a, sta_b):
                nested = tmp_path / sta / f"{day}T000000_{net}_{sta}_{chan}.mseed"
                nested.parent.mkdir(parents=True, exist_ok=True)
                nested.write_bytes(b"")

        n_lags = 2 * int(round(dvv_mod.MAX_LAG_SEC * dvv_mod.TARGET_FS)) + 1
        monkeypatch.setattr(
            dvv_mod, "stream_to_daily_spectra",
            lambda *a, **k: (np.zeros((dvv_mod.MIN_VALID_WINDOWS, 8)), None),
        )
        monkeypatch.setattr(
            dvv_mod, "_day_ccf", lambda *a, **k: np.ones(n_lags, dtype=np.float32)
        )

        days, ccf, pairs, lags = dvv_mod.compute_or_update_ccf_cache(
            [tmp_path], fmin=0.5, fmax=2.0, cache_npz=tmp_path / "cache.npz"
        )
        assert sorted(days.tolist()) == ["20261201", "20261202"]
        assert ccf.shape[0] == 2

    def test_update_ml_view_body_con_scalar_subquery_correlata(self, tmp_path):
        """Regressione reale: il body di ml_features_ready_view contiene
        generate_series con scalar subquery ((SELECT min/max FROM ...)) dentro
        CTE -> DuckDB 'Non-inner join on correlated columns'. La
        materializzazione in tabella ml_features_base_mat deve evitarlo."""
        from scripts.run_dvv_pipeline import update_ml_view

        db_path = tmp_path / "test4.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("CREATE TABLE raw_deltas (arrival_iso TIMESTAMP, station_code VARCHAR, delta_seconds DOUBLE)")
        con.execute("INSERT INTO raw_deltas VALUES ('2026-12-14 01:00:00', 'CAAM', 0.5), ('2026-12-14 02:00:00', 'CBAG', 0.6)")
        con.execute("""
            CREATE TABLE subsurface_dvv_daily (
                date DATE, dv_v_med DOUBLE, dv_v_iqr DOUBLE,
                dv_v_grad_5d DOUBLE, dv_v_zscore DOUBLE,
                cc_med DOUBLE, n_pairs INTEGER, is_baseline BOOLEAN
            )
        """)
        con.execute("INSERT INTO subsurface_dvv_daily VALUES ('2026-12-13', -0.5, 0.1, 0.01, -1.0, 0.9, 6, true)")
        con.execute("""
            CREATE VIEW ml_features_ready_view AS
            WITH grid AS (
                SELECT grid.ts AS timestamp
                FROM generate_series(
                    date_trunc('hour', (SELECT min(arrival_iso) FROM raw_deltas)),
                    date_trunc('hour', (SELECT max(arrival_iso) FROM raw_deltas)),
                    INTERVAL 1 HOUR
                ) AS grid(ts)
            )
            SELECT g.timestamp, count(r.station_code) AS n FROM grid g
            LEFT JOIN raw_deltas r ON date_trunc('hour', r.arrival_iso) = g.timestamp
            GROUP BY g.timestamp
        """)
        con.close()

        update_ml_view(db_path)

        con = duckdb.connect(str(db_path), read_only=True)
        cols = [r[0] for r in con.execute("DESCRIBE ml_features_ready_view").fetchall()]
        assert "dv_v_med" in cols
        rows = con.execute("SELECT timestamp, dv_v_med FROM ml_features_ready_view ORDER BY timestamp").fetchall()
        assert rows and rows[0][1] == -0.5  # 2026-12-14 01:00 -> dvv del 13
        con.close()


class TestEmptyCacheGuards:
    def test_compute_network_dvv_empty_days_no_crash(self):
        """Cache CCF vuota (0 giorni): nessuna KeyError, DataFrame vuoti con colonne."""
        from src.interferometry.dvv import compute_network_dvv
        days = np.array([], dtype=str)
        ccf = np.zeros((0, 6, 1001), dtype=np.float32)
        lags = np.arange(-500, 501) / 20.0
        df_net, df_pairs = compute_network_dvv(days, ccf, [("A", "B")] * 6, lags)
        assert df_net.empty and "dv_v_q75" in df_net.columns
        assert df_pairs.empty and list(df_pairs.columns) == ["date", "pair", "dv_v", "cc"]

    def test_run_regimes_surf_cache_vuota_non_crash(self, tmp_path):
        """Cache superficiale con 0 giorni: warning e DataFrame vuoto, no crash."""
        from src.interferometry.regimes import run_regimes_from_caches
        deep = tmp_path / "deep.npz"
        surf = tmp_path / "surf.npz"
        np.savez(deep, days=np.array(["20261201"]), ccf=np.zeros((1, 1, 1001), dtype=np.float32), pairs=np.array(["A-B"]))
        np.savez(surf, days=np.array([], dtype=str), ccf=np.zeros((0, 1, 1001), dtype=np.float32), pairs=np.array(["A-B"]))
        df = run_regimes_from_caches(tmp_path / "db.duckdb", deep, surf)
        assert isinstance(df, pd.DataFrame) and df.empty
