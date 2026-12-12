"""Test per scripts/geodetic_coverage_census.py — D3-G.0: censimento
READ-ONLY delle coperture delle serie di stato crostale nel DuckDB.

Perimetro Fase A: nessuna scrittura sul DB, nessun dato nuovo, nessuna
modifica a contratto D1/vista ML/consumer. Verifica: inventario, estremi,
risoluzione, completezza, buchi, intersezioni col catalogo e con le
finestre b-value; tabelle assenti/vuote/senza colonna temporale dichiarate.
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
    """DB di test: serie daily con buco, serie oraria continua, catalogo
    sismico DISGIUNTO dalle serie (il caso reale che motiva D3-G.0),
    tabella vuota, tabella assente dal censimento."""
    db_path = tmp_path / "census.duckdb"
    con = duckdb.connect(str(db_path))

    # subsurface_dvv_daily: 10 giorni con un buco di 3 giorni
    giorni = pd.date_range("2026-09-01", periods=10, freq="D")
    righe = [{"day": str(g.date()), "dvv": 0.001}
             for g in giorni if g.date() not in
             {pd.Timestamp("2026-09-05").date(),
              pd.Timestamp("2026-09-06").date(),
              pd.Timestamp("2026-09-07").date()}]
    con.register("df_dvv", pd.DataFrame(righe))
    con.execute(
        "CREATE TABLE subsurface_dvv_daily AS "
        "SELECT CAST(day AS DATE) AS day, CAST(dvv AS DOUBLE) AS dvv "
        "FROM df_dvv")
    con.unregister("df_dvv")

    # raw_deltas: 24 ore continue di settembre 2026
    ore = pd.date_range("2026-09-01", periods=24, freq="h")
    con.register("df_deltas", pd.DataFrame({
        "arrival_iso": [str(t) for t in ore], "delta_seconds": 9.0}))
    con.execute(
        "CREATE TABLE raw_deltas AS "
        "SELECT CAST(arrival_iso AS TIMESTAMP) AS arrival_iso, "
        "CAST(delta_seconds AS DOUBLE) AS delta_seconds FROM df_deltas")
    con.unregister("df_deltas")

    # catalog_events: FEBBRAIO 2025 (disgiunto dalle serie geodetiche)
    con.execute("""
        CREATE TABLE catalog_events (
            event_id VARCHAR, time TIMESTAMP, latitude DOUBLE,
            longitude DOUBLE, magnitude DOUBLE)
    """)
    con.execute(
        "INSERT INTO catalog_events VALUES "
        "('E1', TIMESTAMP '2025-02-17 05:00:00', 40.82, 14.14, 4.0), "
        "('E2', TIMESTAMP '2025-02-18 05:00:00', 40.83, 14.13, 3.6)")

    # tabella VUOTA (dichiarata, mai saltata)
    con.execute("CREATE TABLE anomalies (time TIMESTAMP, kind VARCHAR)")

    con.close()
    return db_path


def _get(report, nome):
    return next(t for t in report["tabelle"] if t["tabella"] == nome)


class TestCensimento:
    def test_serie_daily_con_buco(self, db_censimento):
        """Estremi, completezza e buco piu' lungo dichiarati con numeri
        verificabili (7 giorni con dati su 10 attesi, buco 3)."""
        report = gcc.census(db_censimento)
        t = _get(report, "subsurface_dvv_daily")
        assert t["stato"] == "OK"
        assert t["risoluzione_inferita"] == "giornaliera"
        assert t["passi_attesi"] == 10
        assert t["passi_con_dati"] == 7
        assert t["pct_completezza"] == 70.0
        assert t["n_buchi"] == 3
        assert t["buco_piu_lungo_passi"] == 3

    def test_serie_oraria_continua(self, db_censimento):
        report = gcc.census(db_censimento)
        t = _get(report, "raw_deltas")
        assert t["stato"] == "OK"
        assert t["risoluzione_inferita"] == "oraria"
        assert t["passi_attesi"] == 24
        assert t["passi_con_dati"] == 24
        assert t["n_buchi"] == 0

    def test_catalogo_disgiunto_intersezione_zero(self, db_censimento):
        """Il caso reale D3-G.0: catalogo a febbraio 2025, serie geodetiche
        a settembre 2026 -> sovrapposizione 0 giorni, dichiarata."""
        report = gcc.census(db_censimento)
        assert report["intersezioni_con_catalogo"]["subsurface_dvv_daily"][
            "giorni_di_sovrapposizione"] == 0
        assert report["intersezioni_con_catalogo"]["raw_deltas"][
            "giorni_di_sovrapposizione"] == 0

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
    def test_finestre_b_dentro_la_serie(self, db_censimento, tmp_path):
        """--bvalue-csv: 3 finestre OK, 2 dentro la copertura della serie
        oraria, 1 fuori: contate separatamente per ogni tabella."""
        csv = tmp_path / "bvalue_72h.csv"
        pd.DataFrame({
            "timestamp": ["2026-09-01T05:00:00", "2026-09-01T12:00:00",
                          "2025-02-17T05:00:00"],
            "status": ["ok", "ok", "ok"],
            "b_value": [0.7, 0.7, 0.7],
        }).to_csv(csv, index=False)
        report = gcc.census(db_censimento, bvalue_csv=csv)
        inter = report["intersezioni_con_bvalue"]["raw_deltas"]
        assert inter["finestre_b_ok_totali"] == 3
        assert inter["finestre_b_ok_dentro_la_serie"] == 2
        # la serie daily inizia il 2026-09-01: entrambe le finestre di
        # settembre sono dentro la sua copertura giornaliera
        inter_dvv = report["intersezioni_con_bvalue"]["subsurface_dvv_daily"]
        assert inter_dvv["finestre_b_ok_dentro_la_serie"] == 2


class TestCLI:
    def test_main_scrive_report(self, db_censimento, tmp_path):
        out = tmp_path / "census_report.json"
        rc = gcc.main(["--db-path", str(db_censimento),
                       "--output", str(out)])
        assert rc == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["db_path"] == str(db_censimento)
        assert any(t["tabella"] == "raw_deltas" for t in report["tabelle"])
