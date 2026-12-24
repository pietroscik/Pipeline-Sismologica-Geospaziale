"""Test per scripts/backfill_dvv_gaps.py."""
import sys
from datetime import date
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.backfill_dvv_gaps import contiguous_ranges, find_missing_days  # noqa: E402


def _mk_db(path: Path, days: list[str]):
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE subsurface_dvv_daily (date TIMESTAMP PRIMARY KEY)")
    for d in days:
        con.execute("INSERT INTO subsurface_dvv_daily VALUES (?)", [d])
    con.close()


def test_find_missing_days(tmp_path):
    db = tmp_path / "db.duckdb"
    _mk_db(db, ["2026-11-26", "2026-11-29", "2026-12-16"])
    missing = find_missing_days(db, date(2026, 12, 17))
    assert "2026-11-27" in missing and "2026-11-28" in missing
    assert "2026-11-26" not in missing and "2026-12-17" in missing
    assert len(missing) == 19  # 27,28,30 nov + 1..15 dic + 17 dic


def test_find_missing_days_empty_db_requires_min_date(tmp_path):
    db = tmp_path / "db.duckdb"
    _mk_db(db, [])
    with pytest.raises(ValueError):
        find_missing_days(db, date(2026, 12, 2))
    assert find_missing_days(db, date(2026, 12, 2), date(2026, 12, 1)) == ["2026-12-01", "2026-12-02"]


def test_contiguous_ranges():
    days = ["2026-11-27", "2026-11-28", "2026-11-29", "2026-12-05"]
    assert contiguous_ranges(days) == [("2026-11-27", "2026-11-30"), ("2026-12-05", "2026-12-06")]
    assert contiguous_ranges([]) == []


def test_cmd_dvv_range_stringhe(tmp_path, monkeypatch):
    """Regressione: _run deve ricevere solo stringhe (TypeError su date object)."""
    import scripts.backfill_dvv_gaps as bf
    captured = []
    monkeypatch.setattr(bf.subprocess, "run", lambda cmd, **kw: captured.append(cmd))
    bf._run(["prog", "--end", (date(2026, 12, 14) - __import__("datetime").timedelta(days=1)).isoformat()], 60, False)
    assert all(isinstance(a, str) for a in captured[0])


def test_default_paths_derivati_da_db(tmp_path, monkeypatch):
    """I default di waveform-dir/cache devono puntare alla data dir del DB,
    non alla CWD (su Colab il repo e' in una sottocartella di Drive)."""
    import scripts.backfill_dvv_gaps as bf
    db = tmp_path / "data" / "db" / "test.duckdb"
    db.parent.mkdir(parents=True)
    _mk_db(db, ["2026-12-16"])
    calls = []
    monkeypatch.setattr(bf, "_run", lambda cmd, timeout, dry_run: calls.append(cmd))
    monkeypatch.setattr(sys, "argv",
                        ["prog", "--db-path", str(db), "--end", "2026-12-17"])
    bf.main()
    assert calls, "nessun comando eseguito"
    data_dir = db.resolve().parent.parent
    dl_cmd, dvv_cmd = calls[0], calls[-1]
    assert str(data_dir / "waveforms") in dl_cmd
    assert str(data_dir / "ccf_cache" / "ccf_6pairs_0.5_2.0Hz.npz") in dvv_cmd
