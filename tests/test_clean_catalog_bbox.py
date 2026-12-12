"""Test per scripts/clean_catalog_events_bbox.py — pulizia AUDITATA del
catalogo eventi fuori bbox Campi Flegrei (audit 2026-12-11, P0 qualità dati).

Caso reale riprodotto: catalog_events con eventi flegrei + eventi NAZIONALI
(Appennino/Tirreno) ingeriti storicamente da un CSV senza filtro geografico.
Lo script deve: contare (dry-run), eliminare SOLO i fuori bbox con
coordinate presenti (--apply), NON eliminare gli eventi con coordinate NULL,
persistere l'audit (backup + sha256) PRIMA della DELETE, ripristinare in
modo verificabile (--restore) e restare idempotente.
"""
import hashlib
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
    # Coordinate NULL: NON eliminabile (non verificabile), da segnalare
    {"event_id": "NULL1", "time": "2026-10-25T08:00:00", "latitude": None,
     "longitude": None, "depth_km": 2.0, "mag_type": "ML", "magnitude": 4.0,
     "event_location_name": "non localizzato", "event_type": "earthquake"},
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


def _ids(db_path):
    con = duckdb.connect(str(db_path), read_only=True)
    ids = sorted(r[0] for r in con.execute(
        "SELECT event_id FROM catalog_events").fetchall())
    con.close()
    return ids


class TestDryRun:
    def test_dry_run_non_modifica_e_classifica(self, db_inquinato, tmp_path):
        """Senza --apply il DB resta INTATTO; il report classifica a tre vie:
        1 in_bbox, 2 fuori_bbox, 1 null_coords (con coordinate mancanti
        contate ESPPLICITAMENTE, non sommate ai fuori bbox)."""
        report_path = tmp_path / "report.json"
        rc = clean.main([
            "--db-path", str(db_inquinato), "--report", str(report_path)])
        assert rc == 0
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["totale_eventi"] == 4
        assert report["in_bbox"] == 1
        assert report["fuori_bbox"] == 2
        assert report["null_coords"] == 1
        assert report["gravi_fuori_bbox_mag3.5"] == 1  # NAT1 M4.5


class TestApply:
    def test_apply_rimuove_solo_fuori_bbox_con_coordinate(self, db_inquinato,
                                                          tmp_path):
        """--apply elimina SOLO i fuori bbox con coordinate presenti;
        l'evento con coordinate NULL resta (non verificabile spazialmente)."""
        rc = clean.main([
            "--db-path", str(db_inquinato), "--apply",
            "--report", str(tmp_path / "report.json")])
        assert rc == 0
        assert _ids(db_inquinato) == ["CF1", "NULL1"]

    def test_audit_persistente_prima_della_delete(self, db_inquinato, tmp_path):
        """Il backup COMPLETO delle righe rimosse (CSV) esiste, il suo sha256
        e' registrato nel report, contiene esattamente i due nazionali."""
        report_path = tmp_path / "report.json"
        rc = clean.main([
            "--db-path", str(db_inquinato), "--apply",
            "--report", str(report_path)])
        assert rc == 0
        report = json.loads(report_path.read_text(encoding="utf-8"))
        backup_path = Path(report["apply"]["backup_path"])
        assert backup_path.exists()
        # sha256 del backup verificabile indipendentemente
        sha = hashlib.sha256(backup_path.read_bytes()).hexdigest()
        assert sha == report["apply"]["backup_sha256"]
        # il backup contiene TUTTE le righe eliminate (coerenza audit)
        backup = pd.read_csv(backup_path)
        assert sorted(backup["event_id"]) == ["NAT1", "NAT2"]
        assert report["apply"]["eliminati"] == 2
        assert report["apply"]["backup_righe"] == 2

    def test_apply_idempotente(self, db_inquinato, tmp_path):
        """Il secondo --apply non elimina nulla (fuori_bbox gia' puliti),
        ma NULL1 resta SEMPRE (mai cancellato)."""
        for i in range(2):
            rc = clean.main([
                "--db-path", str(db_inquinato), "--apply",
                "--report", str(tmp_path / f"report{i}.json")])
            assert rc == 0
        assert _ids(db_inquinato) == ["CF1", "NULL1"]


class TestRestore:
    def test_ripristino_verificabile(self, db_inquinato, tmp_path):
        """Dopo --apply, --restore dal backup riporta TUTTE le righe
        (CF1 incluso, idempotente sulla chiave event_id)."""
        report_path = tmp_path / "report.json"
        clean.main([
            "--db-path", str(db_inquinato), "--apply",
            "--report", str(report_path)])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        backup_path = Path(report["apply"]["backup_path"])

        rc = clean.main([
            "--db-path", str(db_inquinato), "--restore", str(backup_path)])
        assert rc == 0
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]
        # secondo restore: idempotente, nessun duplicato
        rc = clean.main([
            "--db-path", str(db_inquinato), "--restore", str(backup_path)])
        assert rc == 0
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]


class TestPredicatoBbox:
    """Confini INCLUSIVI e stessa condizione SQL in classificazione/DELETE
    (audit 2026-12-11, punto 1 e 5)."""

    BBOX = {"lat_min": 40.0, "lat_max": 41.0,
            "lon_min": 13.0, "lon_max": 14.0}

    @pytest.fixture
    def db_bordi(self, tmp_path):
        """DB con eventi esattamente SUL bordo, fuori e con coordinate NULL."""
        db_path = tmp_path / "bordi.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("""
            CREATE TABLE catalog_events (
                event_id VARCHAR PRIMARY KEY, time TIMESTAMP, latitude DOUBLE,
                longitude DOUBLE, depth_km DOUBLE, mag_type VARCHAR,
                magnitude DOUBLE, event_location_name VARCHAR,
                event_type VARCHAR)
        """)
        con.execute("""
            CREATE TABLE stations (
                station_code VARCHAR, network VARCHAR, latitude DOUBLE,
                longitude DOUBLE, easting DOUBLE, northing DOUBLE,
                elevation DOUBLE, location VARCHAR)
        """)
        # bbox derivato da stazioni C* esattamente [40.0, 41.0] x [13.0, 14.0]
        con.execute(
            "INSERT INTO stations VALUES "
            "('C1', 'IV', 40.15, 13.15, 0, 0, 0, 'CF'),"
            "('C2', 'IV', 40.85, 13.85, 0, 0, 0, 'CF')"
        )
        con.execute("""
            INSERT INTO catalog_events VALUES
              ('BORDO_SO', TIMESTAMP '2026-01-01 00:00:00', 40.0, 13.0,
               2.0, 'ML', 1.0, 'bordo sud-ovest', 'earthquake'),
              ('BORDO_NE', TIMESTAMP '2026-01-01 01:00:00', 41.0, 14.0,
               2.0, 'ML', 1.0, 'bordo nord-est', 'earthquake'),
              ('FUORI',    TIMESTAMP '2026-01-01 02:00:00', 42.0, 13.0,
               2.0, 'ML', 1.0, 'fuori', 'earthquake'),
              ('NULLC',    TIMESTAMP '2026-01-01 03:00:00', NULL, NULL,
               2.0, 'ML', 1.0, 'null', 'earthquake')
        """)
        con.close()
        return db_path

    def test_confini_inclusivi_e_null_non_cancellati(self, db_bordi, tmp_path):
        """Gli eventi ESATTAMENTE sul bordo sono DENTRO (BETWEEN inclusivo);
        FUORI viene rimosso; NULLC resta."""
        rc = clean.main([
            "--db-path", str(db_bordi), "--apply",
            "--report", str(tmp_path / "r.json")])
        assert rc == 0
        assert _ids(db_bordi) == ["BORDO_NE", "BORDO_SO", "NULLC"]
        report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
        assert report["in_bbox"] == 2       # entrambi i bordi
        assert report["fuori_bbox"] == 1
        assert report["null_coords"] == 1

    def test_predicati_coerenti_tra_audit_e_delete(self):
        """Classificazione e DELETE usano la STESSA definizione: il predicato
        'fuori bbox' e' l'esplicito negato di 'in bbox' (con coordinate
        presenti). Verifica su un caso limite: bordo esatto e' dentro."""
        inside = clean._in_bbox_sql(self.BBOX)
        fuori = clean._fuori_bbox_sql(self.BBOX)
        assert "BETWEEN" in inside and "BETWEEN" in fuori
        # il bordo esatto NON e' nel predicato 'fuori' (e' dentro)
        assert "NOT (latitude BETWEEN 40.0" in fuori
