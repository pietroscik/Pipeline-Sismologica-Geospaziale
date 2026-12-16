"""Test: event_count_24h presente nella vista SQL e nel contratto ML (issue #81)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_event_count_in_view_sql():
    sql = (PROJECT_ROOT / "ingest_runs_to_db.py").read_text()
    assert "event_count_24h" in sql
    assert "COUNT(*)" in sql and "INTERVAL '24' HOUR" in sql


def test_event_count_in_contract():
    from src.ml_contract import FEATURE_NAMES
    assert "event_count_24h" in FEATURE_NAMES
