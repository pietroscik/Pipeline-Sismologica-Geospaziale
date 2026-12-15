"""Test per scripts/generate_run_report.py — report consolidato di un run."""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_run_report as grr  # noqa: E402


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "runs" / "dayrun_test"
    (d / "reports").mkdir(parents=True)
    (d / "mobile_analysis").mkdir(parents=True)
    (d / "reports" / "divergence_regimes_timeseries.png").write_bytes(b"PNG")
    (d / "reports" / "diagnostics.csv").write_text("a,b\n1,2\n")
    (d / "mobile_analysis" / "alerts.csv").write_text("x\n1\n")
    (d / "interim").mkdir()
    (d / "interim" / "catalog_events.csv").write_text("event_id\nev1\n")
    return d


class TestBuildMarkdown:
    def test_contiene_sezioni_principali(self, run_dir):
        db = {"db_exists": True, "regime": {"date": "2026-12-15", "id": 4,
               "label": "Divergenza Doppia", "spatial_iqr": 0.6, "vert_conv_14d": -0.36},
               "catalog_count": 950, "last_catalog_event": "2026-12-14", "ml_view_rows": 700}
        alerts = {"exists": True, "total": 3, "by_level": {"HIGH": 2, "CRITICAL": 1},
                  "last_alert": "2026-12-15T10:00:00"}
        files = grr.list_run_files(run_dir)
        md = grr.build_markdown("dayrun_test", run_dir, db, alerts, files, "2026-12-15 12:00:00 UTC")
        assert "# Report consolidato" in md
        assert "dayrun_test" in md
        assert "Divergenza Doppia" in md
        assert "950" in md
        assert "CRITICAL=1" in md
        assert "divergence_regimes_timeseries.png" in md

    def test_gestisce_dati_mancanti(self, run_dir):
        db = {"db_exists": False, "regime": None, "catalog_count": None,
              "ml_view_rows": None, "last_catalog_event": None}
        alerts = {"exists": False, "total": 0, "by_level": {}}
        md = grr.build_markdown("dayrun_vuoto", run_dir, db, alerts, {}, "2026-12-15 12:00:00 UTC")
        assert "assente" in md
        assert "Nessun alert registrato" in md
        assert "Nessun file trovato" in md


class TestListRunFiles:
    def test_lista_run_files(self, run_dir):
        files = grr.list_run_files(run_dir)
        assert "reports" in files
        assert "divergence_regimes_timeseries.png" in files["reports"]
        assert "mobile_analysis" in files
        assert "interim" in files

    def test_cartella_vuota(self, tmp_path):
        empty = tmp_path / "runs" / "empty"
        empty.mkdir(parents=True)
        files = grr.list_run_files(empty)
        assert files == {}


class TestCollectAlerts:
    def test_alerts_mancanti(self, tmp_path):
        result = grr.collect_alerts(tmp_path / "nope.csv", "run")
        assert result["exists"] is False
        assert result["total"] == 0

    def test_alerts_presenti(self, tmp_path):
        csv = tmp_path / "alerts_log.csv"
        csv.write_text("timestamp,level\n2026-12-15T10:00:00,HIGH\n2026-12-15T11:00:00,CRITICAL\n")
        result = grr.collect_alerts(csv, "run")
        assert result["exists"] is True
        assert result["total"] == 2
        assert result["by_level"] == {"HIGH": 1, "CRITICAL": 1}
