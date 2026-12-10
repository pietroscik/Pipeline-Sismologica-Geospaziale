"""
Test Fase A (audit 2026-12-10): integrita' e provenienza dei dati.

- sync catalogo: STATO ESPLICITO per blocco (ok/empty/failed) — un errore di
  acquisizione NON e' piu' indistinguibile da un'assenza di eventi (sez 2.2, P0)
- certificazione: un solo blocco FAILED rende la sync NOT_CERTIFIED e alza
  SystemExit; il log catalog_sync_log registra stato e copertura
- dedup per prossimita' SPAZIO-TEMPORALE (sez 2.3): due eventi coevi con
  epicentri a >5 km NON vengono fusi
- nightly job (sez 8.5, P0): comando di ingestione conforme al contratto CLI
  di continuous_ingestion.py (--stations-csv required); il CSV dimostrativo
  non puo' guidare la predizione senza opt-in
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.sync_ingv_catalog import (  # noqa: E402
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_OK,
    upsert_catalog,
)


def _make_db(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(tmp_path / "test.duckdb"))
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
    return con


def _events_df(rows: list[dict]) -> pd.DataFrame:
    base = dict(time=pd.Timestamp("2026-11-01T00:00:00"), latitude=40.82,
                longitude=14.14, depth_km=2.0, mag_type="ML", magnitude=4.0,
                event_location_name="CF", event_type="earthquake")
    return pd.DataFrame([{**base, "event_id": f"E{i}", **r} for i, r in enumerate(rows)])


class TestUpsertDedupSpaziale:
    def test_coevi_epicentri_diversi_non_fusi(self, tmp_path):
        """Sez 2.3: stesso istante e magnitudo ma epicentri a ~30 km ->
        due eventi DISTINTI, entrambi inseriti."""
        con = _make_db(tmp_path)
        df = _events_df([
            {"latitude": 40.82, "longitude": 14.14},
            {"latitude": 41.05, "longitude": 14.30},  # ~30 km: oltre DEDUP_MAX
        ])
        df["event_id"] = ["EV1", "EV2"]
        assert upsert_catalog(con, df) == 2
        n = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
        assert n == 2
        con.close()

    def test_coevi_epicentri_vicini_fusi(self, tmp_path):
        """Stesso istante, magnitudo e epicentro a ~1 km: stesso evento."""
        con = _make_db(tmp_path)
        df = _events_df([
            {"latitude": 40.82, "longitude": 14.14},
            {"latitude": 40.825, "longitude": 14.145},  # ~600 m
        ])
        df["event_id"] = ["EV1", "EV1BIS"]
        assert upsert_catalog(con, df) == 1
        n = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
        assert n == 1
        con.close()


class TestSyncStatiEspliciti:
    """sync_catalog con fetch_events_block monkeypatchato: stati e certificazione."""

    def _sync(self, tmp_path, block_results, period=("2026-01-01", "2026-06-01")):
        """block_results: lista di (df, status) restituiti ai blocchi."""
        from scripts import sync_ingv_catalog as sic

        con_state = {"n": 0}

        def fake_fetch(start, end, bbox, retries=3):
            idx = min(con_state["n"], len(block_results) - 1)
            con_state["n"] += 1
            return block_results[idx]

        sic.fetch_events_block = fake_fetch
        sic.resolve_bbox = lambda db_path: dict(sic.FALLBACK_BBOX)
        db = tmp_path / "sync.duckdb"
        sic.sync_catalog(db, period[0], period[1])
        con = duckdb.connect(str(db), read_only=True)
        log = con.execute("SELECT * FROM catalog_sync_log").df()
        n_tot = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
        con.close()
        return log, n_tot

    def test_tutti_ok_certified(self, tmp_path):
        df = _events_df([{"event_id": "A1"}])
        log, n_tot = self._sync(tmp_path, [(df, STATUS_OK)])
        assert log.loc[0, "status"] == "CERTIFIED"
        assert log.loc[0, "blocks_ok"] == 1
        assert log.loc[0, "blocks_failed"] == 0
        assert log.loc[0, "n_total"] == n_tot == 1
        assert pd.notna(log.loc[0, "catalog_max_ts"])

    def test_blocco_failed_sync_non_certificata(self, tmp_path):
        """Un solo fallimento -> NOT_CERTIFIED + SystemExit (sez 2.2 P0):
        l'errore di acquisizione non puo' passare per assenza di eventi."""
        empty = pd.DataFrame()
        with pytest.raises(SystemExit, match="NON CERTIFICATA"):
            self._sync(tmp_path, [(empty, STATUS_FAILED)])
        con = duckdb.connect(str(tmp_path / "sync.duckdb"), read_only=True)
        log = con.execute("SELECT * FROM catalog_sync_log").df()
        con.close()
        assert log.loc[0, "status"] == "NOT_CERTIFIED"
        assert log.loc[0, "blocks_failed"] == 1

    def test_blocco_empty_legittimo(self, tmp_path):
        """EMPTY (servizio risponde: nessun evento) e' un esito VALIDO:
        sync CERTIFIED con 0 eventi, distinto dal fallimento."""
        empty = pd.DataFrame()
        log, n_tot = self._sync(tmp_path, [(empty, STATUS_EMPTY)])
        assert log.loc[0, "status"] == "CERTIFIED"
        assert log.loc[0, "blocks_empty"] == 1
        assert n_tot == 0

    def test_empty_e_failed_distinti(self, tmp_path):
        """Primo blocco EMPTY (legittimo), secondo FAILED: la sync complessiva
        NON e' certificabile. Periodo annuale -> due blocchi semestrali."""
        empty = pd.DataFrame()
        with pytest.raises(SystemExit, match="NON CERTIFICATA"):
            log, _ = self._sync(
                tmp_path,
                [(empty, STATUS_EMPTY), (empty, STATUS_FAILED)],
                period=("2026-01-01", "2027-01-01"),
            )
            assert log.loc[0, "blocks_empty"] == 1
            assert log.loc[0, "blocks_failed"] == 1


class TestNightlyJob:
    def _load_module(self):
        import importlib.util

        # nightly_job importa `utils` (scripts/utils.py): serve scripts/ nel path
        scripts_dir = str(PROJECT_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        spec = importlib.util.spec_from_file_location(
            "nightly_job", PROJECT_ROOT / "scripts" / "nightly_job.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["nightly_job"] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_ingestion_cmd_contiene_stations_csv(self):
        """Sez 8.5 P0: il comando di ingestione DEVE includere --stations-csv
        (required=True in continuous_ingestion.py: senza di esso argparse
        fallisce con exit 2 e il job non ha mai funzionato)."""
        nj = self._load_module()
        cmd = nj.build_ingestion_cmd("python", "2026-12-01", "2026-12-02",
                                      Path("stations.csv"))
        assert "--stations-csv" in cmd
        assert "stations.csv" in cmd
        assert "--start-date" in cmd and "--end-date" in cmd

    def test_dati_demo_rifiutati_senza_optin(self):
        nj = self._load_module()
        assert nj.validate_live_data(nj.DEMO_DATA_CSV, allow_demo=False) is False

    def test_dati_demo_consentiti_con_optin(self):
        nj = self._load_module()
        assert nj.validate_live_data(nj.DEMO_DATA_CSV, allow_demo=True) is True

    def test_dati_operativi_consentiti(self, tmp_path):
        nj = self._load_module()
        operational = tmp_path / "operativi.csv"
        operational.write_text("a,b\n1,2\n")
        assert nj.validate_live_data(operational, allow_demo=False) is True

    def test_dati_inesistenti_rifiutati(self, tmp_path):
        nj = self._load_module()
        assert nj.validate_live_data(tmp_path / "non_esiste.csv", False) is False
