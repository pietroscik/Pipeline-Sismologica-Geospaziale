"""Test per scripts/clean_catalog_events_bbox.py — pulizia AUDITATA del
catalogo eventi fuori bbox Campi Flegrei (audit 2026-12-11, P0 qualità dati).

Caso reale riprodotto: catalog_events con eventi flegrei + eventi NAZIONALI
(Appennino/Tirreno) ingeriti storicamente da un CSV senza filtro geografico.

Copertura dell'integrità operativa (seconda revisione):
- classificazione a tre vie (in_bbox / fuori_bbox / null_coords), stesso
  predicato SQL in audit e DELETE, confini inclusivi;
- MANIFESTO persistito e VERIFICATO prima della DELETE;
- transazione unica: set congelato, cancellazione parziale -> ROLLBACK;
- --restore: sha256 del backup, schema, event_id, conflitti di contenuto
  rifiutati esplicitamente, idempotenza su righe identiche.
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
def db_inquinato(tmp_path, monkeypatch):
    """DB con schema catalog_events + stations flegree + eventi misti.

    REPORT_DIR puntato su tmp_path: backup e manifesti non finiscono in
    reports/ del repository durante i test.
    """
    monkeypatch.setattr(clean, "REPORT_DIR", tmp_path / "reports")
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


def _apply(db_inquinato):
    """Esegue --apply e restituisce (esito, report); percorsi sotto REPORT_DIR."""
    import datetime as _dt
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    esito = clean.apply(
        db_inquinato,
        clean.REPORT_DIR / f"backup_{ts}.csv",
        clean.REPORT_DIR / f"manifest_{ts}.json",
    )
    return esito


class TestDryRun:
    def test_dry_run_non_modifica_e_classifica(self, db_inquinato, tmp_path):
        """Senza --apply il DB resta INTATTO; il report classifica a tre vie:
        1 in_bbox, 2 fuori_bbox, 1 null_coords (coordinate mancanti contate
        ESPPLICITAMENTE, non sommate ai fuori bbox)."""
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
    def test_apply_rimuove_solo_fuori_bbox_con_coordinate(self, db_inquinato):
        """--apply elimina SOLO i fuori bbox con coordinate presenti;
        l'evento con coordinate NULL resta (non verificabile spazialmente)."""
        esito = _apply(db_inquinato)
        assert esito["eliminati"] == 2
        assert _ids(db_inquinato) == ["CF1", "NULL1"]

    def test_manifesto_persistito_prima_della_delete(self, db_inquinato):
        """Il MANIFESTO (bbox, event_id, conteggi, sha256 del backup) esiste
        dopo l'apply, e' coerente col backup e contiene l'esatto set
        eliminato. La persistenza AVANTI alla DELETE e' garantita dal
        flusso interno (test rollback: se la verifica fallisce, la DELETE
        non parte)."""
        esito = _apply(db_inquinato)
        manifest_path = Path(esito["manifest_path"])
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["event_id_da_eliminare"] == ["NAT1", "NAT2"]
        assert manifest["conteggi"]["righe_da_eliminare"] == 2
        assert manifest["bbox"] == esito.get("bbox", manifest["bbox"])
        # sha256 del backup verificabile indipendentemente
        backup_path = Path(manifest["backup_path"])
        assert backup_path.exists()
        sha = hashlib.sha256(backup_path.read_bytes()).hexdigest()
        assert sha == manifest["backup_sha256"]
        backup = pd.read_csv(backup_path)
        assert sorted(backup["event_id"]) == ["NAT1", "NAT2"]

    def test_delete_parziale_rollback(self, db_inquinato, monkeypatch):
        """ATOMICITA': se la DELETE cancella MENO righe del set congelato
        (simulata con monkeypatch), l'operazione va in ROLLBACK — il DB
        resta intatto e il manifesto resta come prova."""
        def _delete_parziale(con, frozen):
            # simula una cancellazione parziale: elimina solo il primo
            con.register("df_frozen", frozen[["event_id"]].head(1))
            n = con.execute(
                "DELETE FROM catalog_events "
                "WHERE event_id IN (SELECT event_id FROM df_frozen)"
            ).fetchall()[0][0]
            con.unregister("df_frozen")
            return int(n)

        monkeypatch.setattr(clean, "_delete_frozen", _delete_parziale)
        with pytest.raises(RuntimeError, match="CANCELLAZIONE PARZIALE"):
            _apply(db_inquinato)
        # ROLLBACK: il DB e' INTATTO, nessuna riga eliminata
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]

    def test_backup_alterato_abort_prima_della_delete(self, db_inquinato,
                                                      monkeypatch):
        """Se la verifica del manifesto accorge che il backup e' alterato
        (sha non corrisponde), la DELETE NON parte e il DB resta intatto."""
        real_sha = clean._sha256_file
        chiamate = {"n": 0}

        def _sha_che_degrada(path):
            # 1a chiamata (hash del backup appena scritto): reale.
            # Chiamate successive (VERIFICA dal disco): simula un backup
            # alterato o non persistito correttamente tra le due letture.
            chiamate["n"] += 1
            sha = real_sha(path)
            return sha if chiamate["n"] <= 1 else "0" * 64

        monkeypatch.setattr(clean, "_sha256_file", _sha_che_degrada)
        with pytest.raises(RuntimeError, match="sha256"):
            _apply(db_inquinato)
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]

    def test_apply_idempotente(self, db_inquinato):
        """Il secondo --apply non elimina nulla (fuori_bbox gia' puliti),
        ma NULL1 resta SEMPRE (mai cancellato)."""
        _apply(db_inquinato)
        esito2 = _apply(db_inquinato)
        assert esito2["eliminati"] == 0
        assert _ids(db_inquinato) == ["CF1", "NULL1"]


class TestRestore:
    def test_ripristino_verificabile(self, db_inquinato):
        """Dopo --apply, --restore dal MANIFESTO riporta TUTTE le righe
        (CF1 incluso, idempotente: le presenti-identiche sono saltate)."""
        esito = _apply(db_inquinato)
        manifest_path = Path(esito["manifest_path"])

        r1 = clean.restore(db_inquinato, manifest_path)
        assert r1["stato"] == "ok"
        assert r1["inseriti"] == 2
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]
        # secondo restore: righe gia' presenti e IDENTICHE -> saltate
        r2 = clean.restore(db_inquinato, manifest_path)
        assert r2["stato"] == "ok"
        assert r2["inseriti"] == 0
        assert r2["saltati_identici"] == 2
        assert _ids(db_inquinato) == ["CF1", "NAT1", "NAT2", "NULL1"]

    def test_restore_backup_alterato_rifiutato(self, db_inquinato):
        """Backup modificato dopo l'apply (sha256 != manifesto): il restore
        e' RIFIUTATO e il DB resta invariato."""
        esito = _apply(db_inquinato)
        backup_path = Path(esito["backup_path"])
        manifest_path = Path(esito["manifest_path"])
        # alterazione: riga extra nel backup
        df = pd.read_csv(backup_path)
        df.loc[len(df)] = df.iloc[0]
        df.to_csv(backup_path, index=False)

        r = clean.restore(db_inquinato, manifest_path)
        assert r["stato"] == "backup_alterato"
        assert _ids(db_inquinato) == ["CF1", "NULL1"]  # DB invariato

    def test_restore_conflitto_contenuto_rifiutato(self, db_inquinato):
        """Un event_id re-inserito manualmente con contenuto DIVERSO dal
        backup: il restore RIFIUTAF esplicitamente il conflitto, senza
        sovrascrivere ne' duplicare."""
        esito = _apply(db_inquinato)
        manifest_path = Path(esito["manifest_path"])
        # dopo l'apply qualcuno re-inserisce NAT1 con magnitudine diversa
        con = duckdb.connect(str(db_inquinato))
        con.execute(
            "INSERT INTO catalog_events VALUES "
            "('NAT1', TIMESTAMP '2026-10-23 00:23:00', 42.70, 13.14, "
            "8.0, 'ML', 6.0, '9 km W Accumoli (RI)', 'earthquake')"
        )
        con.close()

        r = clean.restore(db_inquinato, manifest_path)
        assert r["stato"] == "conflitto_contenuto"
        assert r["conflitti"] == ["NAT1"]
        # nessuna sovrascrittura: NAT1 resta com'e', NAT2 non e' stato toccato
        con = duckdb.connect(str(db_inquinato), read_only=True)
        mag = con.execute(
            "SELECT magnitude FROM catalog_events "
            "WHERE event_id = 'NAT1'").fetchone()[0]
        con.close()
        assert mag == 6.0

    def test_restore_manifesto_con_backup_rimosso(self, db_inquinato):
        """Manifesto presente ma backup assente: rifiuto esplicito."""
        esito = _apply(db_inquinato)
        Path(esito["backup_path"]).unlink()
        r = clean.restore(db_inquinato, Path(esito["manifest_path"]))
        assert r["stato"] == "backup_assente"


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

    def test_confini_inclusivi_e_null_non_cancellati(self, db_bordi, tmp_path,
                                                     monkeypatch):
        """Gli eventi ESATTAMENTE sul bordo sono DENTRO (BETWEEN inclusivo);
        FUORI viene rimosso; NULLC resta."""
        monkeypatch.setattr(clean, "REPORT_DIR", tmp_path / "reports")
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
