"""Test per scripts/compute_station_stats.py — gestione robusta CSV vuoti."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_csv_vuoto_dopo_filtro_non_crash(tmp_path):
    """CSV delta vuoto (solo header) + filtro stazioni: deve restituire
    un CSV stats vuoto (0 righe) invece di crashare con SystemExit."""
    base = tmp_path / "empty.csv"
    base.write_text("station,channel,delta_seconds\n")
    stations = tmp_path / "st.txt"
    stations.write_text("CAAM\n")
    out = tmp_path / "stats.csv"
    r = subprocess.run([
        sys.executable, str(PROJECT_ROOT / "scripts" / "compute_station_stats.py"),
        "--base-csv", str(base), "--output-csv", str(out),
        "--stations-file", str(stations),
    ], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.exists()
    df = pd.read_csv(out)
    assert len(df) == 0


def test_build_query_url_bbox_rettangolare():
    """download_cf_events con bbox usa min/max lat/lon invece del cerchio."""
    from scripts.download_cf_events import build_query_url
    url = build_query_url("http://x", "2026-12-15T00:00:00", "2026-12-15T23:59:59",
                         40.82, 14.14, 25,
                         bbox=(40.628, 41.035, 13.903, 14.347))
    assert "minlatitude=40.628" in url and "maxlongitude=14.347" in url
    assert "maxradius" not in url
    url2 = build_query_url("http://x", "s", "e", 40.82, 14.14, 25)
    assert "maxradius=25" in url2 and "minlatitude" not in url2
