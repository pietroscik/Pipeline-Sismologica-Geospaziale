"""Test per scripts/plot_delta_timeseries.py — serie storica delta_seconds."""
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import plot_delta_timeseries as pdt  # noqa: E402


@pytest.fixture
def db_with_deltas(tmp_path):
    db_path = tmp_path / "test.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("""
        CREATE TABLE raw_deltas (
            run_id VARCHAR, event_id VARCHAR, network VARCHAR,
            station_code VARCHAR, channel VARCHAR, arrival_epoch DOUBLE,
            arrival_iso TIMESTAMP, event_reference_epoch DOUBLE, delta_seconds DOUBLE
        )
    """)
    rows = []
    for day in range(1, 11):
        for st in ["CAAM", "CAWE", "CBAG"]:
            rows.append(("r1", f"ev{day}", "IV", st, "HHZ", 0.0,
                         pd.Timestamp(f"2026-12-{day:02d} 01:00:00"), 0.0,
                         -0.5 + day * 0.01))
    con.executemany("INSERT INTO raw_deltas VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.close()
    return db_path


class TestLoadFromDb:
    def test_load_restituisce_colonne(self, db_with_deltas):
        df = pdt.load_from_db(db_with_deltas)
        assert set(df.columns) == {"station_code", "arrival_iso", "delta_seconds"}
        assert len(df) == 30
        assert df["delta_seconds"].notna().all()
