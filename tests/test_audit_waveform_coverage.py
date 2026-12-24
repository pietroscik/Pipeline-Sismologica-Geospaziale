"""Test per scripts/audit_waveform_coverage.py."""
import sys
from pathlib import Path

import duckdb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_waveform_coverage import audit  # noqa: E402


def _mk_db(path: Path, dvv_days: list[str], energy: list[tuple[str, str, str]]):
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE subsurface_dvv_daily (date TIMESTAMP PRIMARY KEY)")
    for d in dvv_days:
        con.execute("INSERT INTO subsurface_dvv_daily VALUES (?)",
                    [f"{d[:4]}-{d[4:6]}-{d[6:]}"])
    con.execute(
        "CREATE TABLE waveform_energy_hourly (station_code VARCHAR, channel VARCHAR, hour TIMESTAMP)"
    )
    for day, sta, chan in energy:
        con.execute("INSERT INTO waveform_energy_hourly VALUES (?, ?, ?)",
                    [sta, chan, f"{day[:4]}-{day[4:6]}-{day[6:]} 00:00:00"])
    con.close()


def _mk_mseed(root: Path, day: str, sta: str, chan: str = "HHZ") -> Path:
    d = root / sta
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{day}T000000_IV_{sta}_{chan}.mseed"
    f.write_bytes(b"x" * 100)
    return f


def test_audit_verdict(tmp_path):
    db = tmp_path / "db.duckdb"
    _mk_db(db, dvv_days=["20261201"], energy=[("20261201", "CAAM", "HHZ")])
    wdir = tmp_path / "waveforms"
    _mk_mseed(wdir, "20261201", "CAAM")   # covered: giorno in dvv e in cache
    _mk_mseed(wdir, "20261201", "CBAG")   # partial: giorno in dvv, stazione no in energy
    _mk_mseed(wdir, "20261202", "CAAM")   # orphan: nessun riferimento
    cache = tmp_path / "ccf.npz"
    np.savez(cache, days=np.array(["20261201"]), ccf=np.zeros((1, 1, 3), dtype=np.float32))

    df = audit(db, [wdir], cache, tmp_path / "report.csv", require_energy=True)
    v = df.set_index(["day", "station"])["verdict"].to_dict()
    assert v[("20261201", "CAAM")] == "covered"
    assert v[("20261201", "CBAG")] == "partial"
    assert v[("20261202", "CAAM")] == "orphan"

    # default: energy non vincola, covered = giorno in dvv (+ cache se data)
    df2 = audit(db, [wdir], cache, tmp_path / "report2.csv")
    v2 = df2.set_index(["day", "station"])["verdict"].to_dict()
    assert v2[("20261201", "CBAG")] == "covered"
    assert v2[("20261202", "CAAM")] == "orphan"


def test_audit_senza_cache_e_db_vuoti(tmp_path):
    db = tmp_path / "db.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE subsurface_dvv_daily (date TIMESTAMP PRIMARY KEY)")
    con.execute("CREATE TABLE waveform_energy_hourly (station_code VARCHAR, channel VARCHAR, hour TIMESTAMP)")
    con.close()
    wdir = tmp_path / "waveforms"
    _mk_mseed(wdir, "20261203", "CAAM")
    df = audit(db, [wdir], None, tmp_path / "report.csv")
    assert df.iloc[0]["verdict"] == "orphan"


def test_audit_surf_cache_anti_regressione(tmp_path):
    """Con --surf-cache, covered richiede il giorno in deep E surf."""
    from scripts.audit_waveform_coverage import audit
    db = tmp_path / "db.duckdb"
    _mk_db(db, dvv_days=["20261201", "20261202"], energy=[])
    wdir = tmp_path / "waveforms"
    _mk_mseed(wdir, "20261201", "CAAM")
    _mk_mseed(wdir, "20261202", "CAAM")
    deep = tmp_path / "deep.npz"
    surf = tmp_path / "surf.npz"
    np.savez(deep, days=np.array(["20261201", "20261202"]), ccf=np.zeros((2, 1, 3), dtype=np.float32))
    np.savez(surf, days=np.array(["20261201"]), ccf=np.zeros((1, 1, 3), dtype=np.float32))
    df = audit(db, [wdir], deep, tmp_path / "r.csv", surf_cache=surf)
    v = df.set_index("day")["verdict"].to_dict()
    assert v["20261201"] == "covered"   # in deep e surf
    assert v["20261202"] == "partial"   # solo deep: protetto dalla cancellazione
