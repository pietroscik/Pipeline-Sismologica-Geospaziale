"""Test per scripts/clean_catalog_events_bbox.py — pulizia AUDITATA del
catalogo eventi fuori bbox Campi Flegrei (audit 2026-12-11, P0 qualità dati).

Caso reale riprodotto: catalog_events con eventi flegrei + eventi NAZIONALI
(Appennino/Tirreno) ingeriti storicamente da un CSV senza filtro geografico.
Lo script deve: contare (dry-run), eliminare (--apply), restare idempotente
e scrivere il report di audit.
"""
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import clean_catalog_events_bbox as clean  # noqa: E402

EVENTS = pd.DataFrame([
    # Campi Flegrei (dentro bbox): da conservare
    {"event_id": "CF1", "time": "2026-10-23T01:00:00", "latitude": 40.84,
     "longitude": 14.12, "depth_km": 3.0, "mag_type": "Md", "magnitude": 1.5,
     "event_location_name": "Campi Flegrei", "event_type": "earthquake"},
    # Nazionali (fuori bbox, dal DB reale inquinato): da rimuovere
    {"event_id": "NAT1", "time": "2026-10-23T00:23:00", "latitude": 42.70,
     "longitude": 13.14, "depth_km": 8.0, "mag_type": "ML", "magnitude": 4.5,
     "event_location_name": "9 km W Accumoli (RI)", "event_type": "earthquake"},
    {"event_id": "NAT2", "time": "2026-10-24T12:00:00", "latitude": 38.74,
     "longitude": 14.14, "depth_km": 2.0, "mag_type": "ML", "magnitude": 3.4,
     "event_location_name": "Tirreno Meridionale [Mare]", "event_type": "earthquake"},
])


@pytest.fixture
def db_inquinato(tmp_path):
    """DB con schema catalog_events + stations flegree + eventi misti."""
    db_path = tmp_path / "test_clean.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("""
        CREATE TABLE catalog_events (
            event_id VARCHAR PRIMARY KEY, time TIMESTAMP, latitude DOUBLE,
            longitude DOUBLE, depth_km DOUBLE, mag_type VARCHAR,
            magnitude DOUBLE, event_location_name VARCHAR, event_type VARCHAR
        )
    """)
    # stations flegree C*: il bbox canonico deriva da qui (+0.15 margine)
    con.execute("""
        CREATE TABLE stations (
            station_code VARCHAR, network VARCHAR, latitude DOUBLE,
            longitude DOUBLE, easting DOUBLE, northing DOUBLE,
            elevation DOUBLE, location VARCHAR
        )
    """)
    con.execute(
        "INSERT INTO stations VALUES "
        "('CASBF', 'IV', 40.821, 14.148, 0, 0, 0, 'CF'),"
        "('CEVHN', 'IV', 40.848, 14.219, 0, 0, 0, 'CF')"
    )
    con.register("df_events", EVENTS)
    con.execute("""
        INSERT INTO catalog_events
        SELECT event_id, time, latitude, longitude, depth_km, mag_type,
               magnitude, event_location_name, event_type
        FROM df_events
    """)
    con.unregister("df_events")
    con.close()
    return db_path


def _count(db_path):
    con = duckdb.connect(str(db_path), read_only=True)
    n = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
    con.close()
    return n


class TestDryRun:
    def test_dry_run_non_modifica(self, db_inquinato, tmp_path):
        """Senza --apply il DB resta INTATTO e il report conta i 2 nazionali."""
        report_path = tmp_path / "report.json"
        rc = clean.main([
            "--db-path", str(db_inquinato), "--report", str(report_path)])
        assert rc == 0
        assert _count(db_inquinato) == 3  # nulla di rimosso
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["fuori_bbox"] == 2
        assert report["in_bbox"] == 1
        assert report["gravi_fuori_bbox_mag3.5"] == 1  # NAT1 M4.5


class TestApply:
    def test_apply_rimuove_solo_nazionali(self, db_inquinato, tmp_path):
        """--apply elimina SOLO i fuori bbox; i CF restano; report con esito."""
        report_path = tmp_path / "report.json"
        rc = clean.main([
            "--db-path", str(db_inquinato), "--apply", "--report",
            str(report_path)])
        assert rc == 0
        con = duckdb.connect(str(db_inquinato), read_only=True)
        ids = [r[0] for r in con.execute(
            "SELECT event_id FROM catalog_events").fetchall()]
        con.close()
        assert ids == ["CF1"]

    def test_apply_idempotente(self, db_inquinato, tmp_path):
        """Il secondo --apply non elimina nulla (fuori_bbox già puliti)."""
        for _ in range(2):
            rc = clean.main([
                "--db-path", str(db_inquinato), "--apply",
                "--report", str(tmp_path / f"report{_}.json")])
            assert rc == 0
        assert _count(db_inquinato) == 1
