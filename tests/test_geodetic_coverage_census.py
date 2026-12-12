"""Test per scripts/geodetic_coverage_census.py — D3-G.0: censimento
READ-ONLY delle coperture delle serie di stato crostale nel DuckDB.

Perimetro Fase A: nessuna scrittura sul DB, nessun dato nuovo, nessuna
modifica a contratto D1/vista ML/consumer. Verifica: inventario, estremi,
risoluzione robusta (con serie irregolare), completezza, buchi, audit delle
righe (NULL/duplicati), intersezioni a TRE livelli (envelope / osservato /
finestra b-value intera) e il caso chiave della revisione: ENVELOPE che
sovrappone ma NESSUN giorno osservato in comune.
"""
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import geodetic_coverage_census as gcc  # noqa: E402


@pytest.fixture
def db_censimento(tmp_path):
    """DB di test: serie daily con buco + righe NULL/duplicate, serie oraria
    continua, serie IRREGOLARE, catalogo con un evento DENTRO l'envelope
    della serie daily ma su un GIORNO NON OSSERVATO (il caso della
    revisione: envelope > 0, osservato comune = 0), tabella vuota."""
    db_path = tmp_path / "census.duckdb"
    con = duckdb.connect(str(db_path))

    # subsurface_dvv_daily: 10 giorni, buco 5-6-7 settembre, UNA riga con
    # day NULL e UNA riga duplicata sul 1 settembre
    giorni = pd.date_range("2026-09-01", periods=10, freq="D")
    righe = [{"day": str(g.date()), "dvv": 0.001}
             for g in giorni if g.date() not in
             {pd.Timestamp("2026-09-05").date(),
              pd.Timestamp("2026-09-06").date(),
              pd.Timestamp("2026-09-07").date()}]
    righe.append({"day": "2026-09-01", "dvv": 0.002})   # duplicato su ts
    righe.append({"day": None, "dvv": 0.003})           # timestamp NULL
    con.register("df_dvv", pd.DataFrame(righe))
    con.execute(
        "CREATE TABLE subsurface_dvv_daily AS "
        "SELECT CAST(day AS DATE) AS day, CAST(dvv AS DOUBLE) AS dvv "
        "FROM df_dvv")
    con.unregister("df_dvv")

    # raw_deltas: 24 ore continue del 1 settembre 2026
    ore = pd.date_range("2026-09-01", periods=24, freq="h")
    con.register("df_deltas", pd.DataFrame({
        "arrival_iso": [str(t) for t in ore], "delta_seconds": 9.0}))
    con.execute(
        "CREATE TABLE raw_deltas AS "
        "SELECT CAST(arrival_iso AS TIMESTAMP) AS arrival_iso, "
        "CAST(delta_seconds AS DOUBLE) AS delta_seconds FROM df_deltas")
    con.unregister("df_deltas")

    # subsurface_dvv_pairs: serie IRREGOLARE (colonna 'date' come nel DB
    # reale, timestamp a intervalli spuri: 5 min, 3 ore, 7 min, 31 ore...:
    # nessun dominante orario/giornaliero)
    con.execute("""
        CREATE TABLE subsurface_dvv_pairs AS SELECT * FROM (VALUES
            (TIMESTAMP '2026-09-01 00:00:00', 0.1),
            (TIMESTAMP '2026-09-01 00:05:00', 0.1),
            (TIMESTAMP '2026-09-01 03:00:00', 0.1),
            (TIMESTAMP '2026-09-01 03:07:00', 0.1),
            (TIMESTAMP '2026-09-02 10:13:00', 0.1),
            (TIMESTAMP '2026-09-03 11:00:00', 0.1)
        ) AS t(date, dv_v)
    """)

    # catalog_events: febbraio 2025 + UN evento il 5 settembre 2026
    # (dentro l'envelope della serie daily, MA su un giorno del suo buco:
    # 5-6-7 settembre NON osservati -> envelope > 0, osservato comune = 0)
    con.execute("""
        CREATE TABLE catalog_events (
            event_id VARCHAR, time TIMESTAMP, latitude DOUBLE,
            longitude DOUBLE, magnitude DOUBLE)
    """)
    con.execute(
        "INSERT INTO catalog_events VALUES "
        "('E1', TIMESTAMP '2025-02-17 05:00:00', 40.82, 14.14, 4.0), "
        "('E2', TIMESTAMP '2025-02-18 05:00:00', 40.83, 14.13, 3.6), "
        "('E3', TIMESTAMP '2026-09-05 12:00:00', 40.83, 14.13, 2.1)")

    # tabella VUOTA (dichiarata, mai saltata)
    con.execute("CREATE TABLE anomalies (time TIMESTAMP, kind VARCHAR)")

    con.close()
    return db_path


def _get(report, nome):
    return next(t for t in report["tabelle"] if t["tabella"] == nome)


class TestCensimento:
    def test_serie_daily_con_buco_e_audit_righe(self, db_censimento):
        """Completezza e buco dichiarati con numeri verificabili (7 giorni
        con dati su 10 attesi, buco 3) + AUDIT righe: totali vs valide vs
        NULL vs duplicate sul timestamp."""
        report = gcc.census(db_censimento)
        t = _get(report, "subsurface_dvv_daily")
        assert t["stato"] == "OK"
        assert t["risoluzione_inferita"] == "giornaliera"
        assert t["passi_attesi"] == 10
        assert t["passi_con_dati"] == 7
        assert t["pct_completezza"] == 70.0
        assert t["n_buchi"] == 3
        assert t["buco_piu_lungo_passi"] == 3
        # audit righe: 7 giorni validi + 1 duplicato + 1 NULL = 9 totali
        assert t["righe_totali"] == 9
        assert t["righe"] == 8                 # con timestamp valido
        assert t["righe_con_timestamp_null"] == 1
        assert t["timestamp_distinti"] == 7
        assert t["righe_duplicate_su_timestamp"] == 1
        # statistiche della risoluzione (differenze tra timestamp distinti)
        assert t["risoluzione_stats"]["intervallo_dominante_h"] == 24

    def test_serie_oraria_continua(self, db_censimento):
        report = gcc.census(db_censimento)
        t = _get(report, "raw_deltas")
        assert t["stato"] == "OK"
        assert t["risoluzione_inferita"] == "oraria"
        assert t["risoluzione_stats"]["intervallo_dominante_h"] == 1
        assert t["passi_attesi"] == 24
        assert t["passi_con_dati"] == 24
        assert t["n_buchi"] == 0

    def test_serie_irregolare_non_forzata(self, db_censimento):
        """Timestamp a intervalli spuri: la serie e' dichiarata IRREGOLARE,
        MAI forzata a oraria/giornaliera; le statistiche delle differenze
        (mediana, quantili, dominante, regolarita') sono riportate."""
        report = gcc.census(db_censimento)
        t = _get(report, "subsurface_dvv_pairs")
        assert t["risoluzione_inferita"] == "irregolare"
        assert t["risoluzione_stats"] is not None
        assert t["risoluzione_stats"]["intervallo_mediano_h"] > 0
        # il dominante (5 minuti = 0.083h arrotondato a 0) non e' ne' 1h
        # ne' 24h: la classificazione robusta rifiuta la forzatura
        assert t["risoluzione_stats"]["intervallo_dominante_h"] not in (1, 24)
        # METRICHE SU GRIGLIA REGOLARE NON VALUTABILI (revisione, rilievo 2):
        # una serie irregolare NON riceve una griglia giornaliera forzata
        assert t["metriche_griglia"] == "non_valutabile_risoluzione_irregolare"
        assert t["passi_attesi"] is None
        assert t["pct_completezza"] is None
        assert t["n_buchi"] is None
        assert t["buco_piu_lungo_passi"] is None
        # ma la copertura sui TIMESTAMP EFFETTIVI resta misurabile
        assert t["giorni_osservati"] == 3  # 1, 2 e 3 settembre

    def test_envelope_non_basta(self, db_censimento):
        """IL CASO CHIAVE della revisione: l'evento E3 (5 settembre 2026) e'
        DENTRO l'envelope della serie daily [1-10 settembre] ma cade nel
        suo buco (5-6-7 non osservati): sovrapposizione envelope > 0,
        GIORNI OSSERVATI IN COMUNE = 0."""
        report = gcc.census(db_censimento)
        i = report["intersezioni_con_catalogo"]["subsurface_dvv_daily"]
        assert i["sovrapposizione_envelope_giorni"] > 0      # si toccano
        assert i["giorni_osservati_comuni"] == 0             # ma non SI VEDONO
        # raw_deltas (1 settembre, oraria): E3 non e' quel giorno
        i2 = report["intersezioni_con_catalogo"]["raw_deltas"]
        assert i2["sovrapposizione_envelope_giorni"] > 0
        assert i2["giorni_osservati_comuni"] == 0

    def test_tabelle_vuote_e_assenti_dichiarate(self, db_censimento):
        """Mai silenzio: la tabella vuota e quelle assenti compaiono nel
        censimento con stato esplicito."""
        report = gcc.census(db_censimento)
        assert _get(report, "anomalies")["stato"] == "VUOTA"
        assert _get(report, "subsurface_regimes_daily")["stato"] == \
            "ASSENTE_NEL_DB"

    def test_read_only(self, db_censimento):
        """Il censimento NON modifica il DB: conteggi invariati prima/dopo."""
        def counts():
            con = duckdb.connect(str(db_censimento), read_only=True)
            n = con.execute(
                "SELECT count(*) FROM catalog_events").fetchall()[0][0]
            con.close()
            return n
        prima = counts()
        gcc.census(db_censimento)
        assert counts() == prima


class TestIntersezioneBValue:
    def test_semantica_separata_per_tipo_copertura(self, db_censimento,
                                                   tmp_path):
        """I TRE livelli con SEMANTICA SEPARATA (revisione, commit 2):
        (1) dentro envelope; (2) stima con osservazione ALLO STESSO
        PASSO; (3) copertura della finestra:
        - serie ORARIA -> 'finestre_72h_interamente_coperte' (oraria
          CONTINUA: qui 0, la copertura e' di 24h);
        - serie GIORNALIERA -> MAI '72h interamente coperte': solo
          'finestre_con_tutti_i_giorni_osservati' (campionata);
        - serie IRREGOLARE -> livello 2/3 NON VALUTABILI."""
        csv = tmp_path / "bvalue_72h.csv"
        pd.DataFrame({
            "timestamp": ["2026-09-01T05:00:00", "2026-09-04T12:00:00",
                          "2025-02-17T05:00:00"],
            "status": ["ok", "ok", "ok"],
            "b_value": [0.7, 0.7, 0.7],
        }).to_csv(csv, index=False)
        report = gcc.census(db_censimento, bvalue_csv=csv)

        oraria = report["intersezioni_con_bvalue"]["raw_deltas"]
        assert oraria["finestre_b_ok_totali"] == 3
        # raw_deltas copre SOLO il 1 settembre: solo la stima del 1 e'
        # dentro envelope (quella del 4 no, ne' quella di febbraio)
        assert oraria["finestre_b_ok_dentro_envelope"] == 1
        assert oraria["tipo_copertura_finestra"] == "oraria_continua"
        # la stima del 1 settembre ha un'osservazione oraria
        assert oraria["stime_con_osservazione_allo_stesso_passo"] == 1
        # nessuna finestra 72h con copertura ORARIA CONTINUA
        assert oraria["finestre_72h_interamente_coperte"] == 0

        daily = report["intersezioni_con_bvalue"]["subsurface_dvv_daily"]
        assert daily["tipo_copertura_finestra"] == "giornaliera_campionata"
        # NESSUN campo 'finestre_72h_interamente_coperte' per la serie
        # giornaliera: tre campioni/giorno NON sono copertura continua
        assert "finestre_72h_interamente_coperte" not in daily
        # finestra del 4 settembre: giorni 1,2,3,4 TUTTI osservati
        # (campionata completa: 4/4 giorni, ma NON continua)
        assert daily["finestre_con_tutti_i_giorni_osservati"] == 1
        # finestra del 1 settembre: giorni 29-31 agosto + 1 settembre,
        # di cui osservato SOLO il 1 (1/4)
        assert daily["giorni_osservati_per_finestra_mediana"] == 2.5

        irreg = report["intersezioni_con_bvalue"]["subsurface_dvv_pairs"]
        assert irreg["stime_con_osservazione_allo_stesso_passo"] is None
        assert irreg["copertura_finestra"] == \
            "non_valutabile_risoluzione_irregolare"

    def test_bvalue_indipendente_dal_catalogo(self, tmp_path):
        """Il confronto b-value NON richiede catalog_events (revisione,
        rilievo 3): DB con SOLO la serie geodetica -> intersezioni
        calcolate comunque."""
        db_path = tmp_path / "solo_serie.duckdb"
        con = duckdb.connect(str(db_path))
        ore = pd.date_range("2026-09-01", periods=24, freq="h")
        con.register("df", pd.DataFrame({
            "arrival_iso": [str(t) for t in ore], "v": 9.0}))
        con.execute(
            "CREATE TABLE raw_deltas AS SELECT CAST(arrival_iso AS "
            "TIMESTAMP) AS arrival_iso, CAST(v AS DOUBLE) AS v FROM df")
        con.unregister("df")
        con.close()

        csv = tmp_path / "bvalue_72h.csv"
        pd.DataFrame({
            "timestamp": ["2026-09-01T05:00:00"], "status": ["ok"],
            "b_value": [0.7],
        }).to_csv(csv, index=False)
        report = gcc.census(db_path, bvalue_csv=csv)
        # catalog assente -> intersezioni catalogo vuote, b-value presenti
        assert report["intersezioni_con_catalogo"] == {}
        assert "raw_deltas" in report["intersezioni_con_bvalue"]
        assert report["intersezioni_con_bvalue"]["raw_deltas"][
            "finestre_b_ok_dentro_envelope"] == 1


class TestCoperturaOrariaContinuaConfini:
    """SEMANTICA dei CONFINI della finestra civile [t-72h, t) (revisione,
    rilievo residuo): con timestamp b-value NON allineato all'ora la
    finestra interseca 73 bucket (due PARZIALI ai bordi). La copertura
    'oraria continua' richiede che OGNI bucket intersecato — inclusi i
    parziali — abbia un'osservazione."""

    def _make_db(self, tmp_path, ore_mancanti=()):
        """Serie oraria completa 1-4 settembre 2026 (96 ore), con eventuali
        bucket orari rimossi."""
        db_path = tmp_path / "confini.duckdb"
        con = duckdb.connect(str(db_path))
        ore = [t for t in pd.date_range("2026-09-01", periods=96, freq="h")
               if t not in set(ore_mancanti)]
        con.register("df", pd.DataFrame({
            "arrival_iso": [str(t) for t in ore], "v": 9.0}))
        con.execute(
            "CREATE TABLE raw_deltas AS SELECT CAST(arrival_iso AS "
            "TIMESTAMP) AS arrival_iso, CAST(v AS DOUBLE) AS v FROM df")
        con.unregister("df")
        con.close()
        return db_path

    def _bvalue_csv(self, tmp_path, timestamps):
        csv = tmp_path / "bvalue.csv"
        pd.DataFrame({
            "timestamp": timestamps, "status": ["ok"] * len(timestamps),
            "b_value": [0.7] * len(timestamps),
        }).to_csv(csv, index=False)
        return csv

    def test_ts_non_allineato_0530_copertura_intera(self, tmp_path):
        """t = 05:30 NON allineato: finestra [1/9 05:30, 4/9 05:30) interseca
        73 bucket (05:00 del 1/9 parziale ... 05:00 del 4/9 parziale):
        serie completa -> copertura oraria continua CONFERMATA."""
        db = self._make_db(tmp_path)
        csv = self._bvalue_csv(tmp_path, ["2026-09-04T05:30:00"])
        r = gcc.census(db, bvalue_csv=csv)["intersezioni_con_bvalue"]["raw_deltas"]
        assert r["tipo_copertura_finestra"] == "oraria_continua"
        assert r["finestre_72h_interamente_coperte"] == 1

    def test_ts_non_allineato_bucket_parziale_mancante(self, tmp_path):
        """Manca ESATTAMENTE il bucket parziale di confine (05:00 del 4/9):
        i 72 bucket pieni ci sono tutti, ma la finestra [05:30 -> 05:30) NON
        e' interamente coperta -> 0 (il controllo dei CONFINI funziona)."""
        db = self._make_db(
            tmp_path, ore_mancanti=[pd.Timestamp("2026-09-04 05:00")])
        csv = self._bvalue_csv(tmp_path, ["2026-09-04T05:30:00"])
        r = gcc.census(db, bvalue_csv=csv)["intersezioni_con_bvalue"]["raw_deltas"]
        assert r["finestre_72h_interamente_coperte"] == 0

    def test_ts_allineato_non_vede_il_bucket_fuori_finestra(self, tmp_path):
        """Controllo di NON-regressione: t = 05:00 ALLINEATO -> finestra
        [1/9 05:00, 4/9 05:00) = 72 bucket esatti (fino alle 04:00 del
        4/9): il bucket mancante 05:00 del 4/9 e' FUORI dalla finestra
        -> la copertura resta 1 (il confine esclude t, come da contratto)."""
        db = self._make_db(
            tmp_path, ore_mancanti=[pd.Timestamp("2026-09-04 05:00")])
        csv = self._bvalue_csv(tmp_path, ["2026-09-04T05:00:00"])
        r = gcc.census(db, bvalue_csv=csv)["intersezioni_con_bvalue"]["raw_deltas"]
        assert r["finestre_72h_interamente_coperte"] == 1

    def test_csv_bvalue_mancante_errore_esplicito(self, db_censimento,
                                                  tmp_path):
        """--bvalue-csv richiesto ma inesistente: ERRORE esplicito (rc=2),
        nessun report apparentemente completo senza la verifica chiesta."""
        rc = gcc.main([
            "--db-path", str(db_censimento),
            "--bvalue-csv", str(tmp_path / "inesistente.csv"),
            "--output", str(tmp_path / "r.json")])
        assert rc == 2
        assert not (tmp_path / "r.json").exists()


class TestCLI:
    def test_main_scrive_report(self, db_censimento, tmp_path):
        out = tmp_path / "census_report.json"
        rc = gcc.main(["--db-path", str(db_censimento),
                       "--output", str(out)])
        assert rc == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["db_path"] == str(db_censimento)
        t = next(t for t in report["tabelle"] if t["tabella"] == "raw_deltas")
        # i campi PRIVATI (uso interno) non finiscono nel report JSON
        assert all(not k.startswith("_") for k in t)
        assert "giorni_osservati_comuni" in report["intersezioni_con_catalogo"][
            "subsurface_dvv_daily"]
