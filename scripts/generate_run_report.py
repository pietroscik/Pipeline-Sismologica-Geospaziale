#!/usr/bin/env python3
"""Report consolidato di un run: unisce tutti gli output in un unico Markdown.

Legge (se presenti):
- DuckDB: ultimo regime strutturale, conteggi catalogo, righe vista ML
- alerts_log.csv: alert generati dal run
- reports/: grafici PNG/CSV prodotti dagli script diagnostici
- mobile_analysis/: output ML del run

Produce: runs/<run_name>/REPORT.md con sommario, stato, alert e collegamenti.

Uso:
    python scripts/generate_run_report.py --run-name dayrun_20261215
    python scripts/generate_run_report.py --run-dir runs/dayrun_20261215
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("generate_run_report")

DEFAULT_DB = PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb"
RUNS_DIR = PROJECT_ROOT / "runs"
ALERTS_CSV = PROJECT_ROOT / "mobile" / "alerts" / "alerts_log.csv"


def _safe_query(con, sql: str) -> list[tuple]:
    try:
        return con.execute(sql).fetchall()
    except Exception as exc:
        logger.warning(f"Query non riuscita ({exc}): {sql[:80]}...")
        return []


def collect_db_summary(db_path: Path) -> dict:
    summary = {"db_exists": db_path.exists(), "regime": None, "catalog_count": None,
               "ml_view_rows": None, "last_catalog_event": None}
    if not db_path.exists():
        return summary
    import duckdb
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = _safe_query(con, """
            SELECT date, regime_id, regime_label, spatial_iqr, vert_conv_14d
            FROM subsurface_regimes_daily ORDER BY date DESC LIMIT 1
        """)
        if rows:
            d, rid, rlabel, siqr, vconv = rows[0]
            summary["regime"] = {
                "date": str(d), "id": rid, "label": rlabel,
                "spatial_iqr": round(float(siqr), 4) if siqr is not None else None,
                "vert_conv_14d": round(float(vconv), 4) if vconv is not None else None,
            }
        rows = _safe_query(con, "SELECT count(*) FROM catalog_events")
        if rows:
            summary["catalog_count"] = rows[0][0]
        rows = _safe_query(con, "SELECT max(time) FROM catalog_events")
        if rows and rows[0][0]:
            summary["last_catalog_event"] = str(rows[0][0])
        rows = _safe_query(con, "SELECT count(*) FROM ml_features_ready_view")
        if rows:
            summary["ml_view_rows"] = rows[0][0]
    finally:
        con.close()
    return summary


def collect_alerts(alerts_csv: Path, run_name: str) -> dict:
    result = {"exists": alerts_csv.exists(), "total": 0, "by_level": {}}
    if not alerts_csv.exists():
        return result
    import pandas as pd
    try:
        df = pd.read_csv(alerts_csv)
    except Exception as exc:
        logger.warning(f"alerts_log.csv non leggibile: {exc}")
        return result
    if df.empty:
        return result
    result["total"] = len(df)
    if "level" in df.columns:
        result["by_level"] = df["level"].astype(str).value_counts().to_dict()
    if "timestamp" in df.columns:
        result["last_alert"] = str(df["timestamp"].iloc[-1])
    return result


def list_run_files(run_dir: Path) -> dict[str, list[str]]:
    out = {}
    for sub in ("reports", "mobile_analysis", "interim", "processed", "waveforms", "maps"):
        d = run_dir / sub
        if d.is_dir():
            files = sorted(p.name for p in d.iterdir() if p.is_file())
            out[sub] = files
    root_files = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    if root_files:
        out["."] = root_files
    return out


def build_markdown(run_name: str, run_dir: Path, db: dict, alerts: dict,
                   files: dict[str, list[str]], generated_at: str) -> str:
    lines = [
        f"# Report consolidato — `{run_name}`",
        "",
        f"_Generato il {generated_at}_",
        "",
        "## Sommario",
        "",
        f"- **Run dir**: `{run_dir.relative_to(PROJECT_ROOT)}`",
        f"- **DB**: {'presente' if db['db_exists'] else 'assente'}"
        f" ({DEFAULT_DB.relative_to(PROJECT_ROOT)})",
    ]
    if db.get("catalog_count") is not None:
        lines.append(f"- **Eventi catalogo**: {db['catalog_count']}"
                     + (f" (ultimo: {db['last_catalog_event']})" if db.get("last_catalog_event") else ""))
    if db.get("ml_view_rows") is not None:
        lines.append(f"- **Righe vista ML**: {db['ml_view_rows']}")
    lines += ["", "## Ultimo regime strutturale", ""]
    if db.get("regime"):
        r = db["regime"]
        lines += [
            f"| Campo | Valore |",
            f"|-------|--------|",
            f"| Data | {r['date']} |",
            f"| Regime | {r['id']} — {r['label']} |",
            f"| spatial_iqr | {r['spatial_iqr']} |",
            f"| vert_conv_14d | {r['vert_conv_14d']} |",
        ]
    else:
        lines.append("_Nessun dato sui regimi nel DB._")
    lines += ["", "## Alert", ""]
    if alerts["exists"] and alerts["total"] > 0:
        lines.append(f"- **Totale alert**: {alerts['total']}")
        if alerts.get("by_level"):
            lines.append("- Per livello: " + ", ".join(f"{k}={v}" for k, v in alerts["by_level"].items()))
        if alerts.get("last_alert"):
            lines.append(f"- Ultimo alert: {alerts['last_alert']}")
    else:
        lines.append("_Nessun alert registrato._")
    lines += ["", "## File del run", ""]
    if files:
        for sub, names in files.items():
            lines.append(f"### `{sub}/` ({len(names)} file)")
            for n in names[:30]:
                lines.append(f"- `{n}`")
            if len(names) > 30:
                lines.append(f"- _... e altri {len(names) - 30} file_")
            lines.append("")
    else:
        lines.append("_Nessun file trovato nella run dir._")
    lines += [
        "",
        "## Comandi per rigenerare i report",
        "",
        "```bash",
        f"python scripts/analyze_dvv_diagnostics.py --db-path {DEFAULT_DB.relative_to(PROJECT_ROOT)} --out-dir {run_dir.relative_to(PROJECT_ROOT)}/reports",
        f"python scripts/plot_divergence_regimes.py --db-path {DEFAULT_DB.relative_to(PROJECT_ROOT)} --out-dir {run_dir.relative_to(PROJECT_ROOT)}/reports",
        f"python scripts/plot_tomography_3d_drift.py --db-path {DEFAULT_DB.relative_to(PROJECT_ROOT)} --out-dir {run_dir.relative_to(PROJECT_ROOT)}/reports",
        f"python scripts/geodetic_coverage_census.py --db {DEFAULT_DB.relative_to(PROJECT_ROOT)}",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report consolidato di un run")
    parser.add_argument("--run-name", type=str, default=None, help="Nome del run in runs/")
    parser.add_argument("--run-dir", type=Path, default=None, help="Percorso diretto della run dir")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=None, help="File Markdown di output (default: runs/<run>/REPORT.md)")
    args = parser.parse_args()

    if args.run_dir:
        run_dir = args.run_dir.resolve()
        run_name = run_dir.name
    elif args.run_name:
        run_name = args.run_name
        run_dir = RUNS_DIR / run_name
    else:
        parser.error("Specificare --run-name o --run-dir")

    if not run_dir.is_dir():
        logger.error(f"Run dir non trovata: {run_dir}")
        sys.exit(1)

    logger.info(f"Generazione report per run '{run_name}' ({run_dir})")
    db = collect_db_summary(args.db_path)
    alerts = collect_alerts(ALERTS_CSV, run_name)
    files = list_run_files(run_dir)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    md = build_markdown(run_name, run_dir, db, alerts, files, generated_at)

    out_path = args.out or (run_dir / "REPORT.md")
    out_path.write_text(md, encoding="utf-8")
    logger.info(f"Report scritto in {out_path}")


if __name__ == "__main__":
    main()
