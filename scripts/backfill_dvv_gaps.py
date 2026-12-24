#!/usr/bin/env python3
"""Backfill automatico dei buchi in subsurface_dvv_daily fino a oggi.

1. Legge i giorni presenti in subsurface_dvv_daily e calcola i giorni
   mancanti nel calendario [min(data esistente), --end].
2. Per ogni range contiguo mancante: scarica i MiniSEED delle stazioni
   delle coppie dv/v (EIDA federator in fallback automatico su INGV).
3. Rilancia run_dvv_pipeline.py sul range mancante (cache CCF incrementale)
   e aggiorna la vista ML.

Uso:
    python scripts/backfill_dvv_gaps.py --db-path data/db/seismic_output.duckdb
    python scripts/backfill_dvv_gaps.py ... --dry-run     # solo elenco buchi
    python scripts/backfill_dvv_gaps.py ... --skip-download # waveform gia' presenti
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils import setup_logger  # noqa: E402
from src.interferometry.dvv import PAIRS  # noqa: E402

logger = setup_logger("backfill_dvv_gaps")

DEFAULT_STATIONS = sorted({s for pair in PAIRS for s in pair})


def find_missing_days(
    db_path: Path, end: date, min_date: date | None = None
) -> list[str]:
    """Giorni mancanti in subsurface_dvv_daily nel calendario [start, end]."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute("SELECT DISTINCT date FROM subsurface_dvv_daily").fetchall()
    except duckdb.Error:
        rows = []
    finally:
        con.close()
    existing = {r[0].date() if hasattr(r[0], "date") else r[0] for r in rows}
    if not existing and min_date is None:
        raise ValueError("subsurface_dvv_daily vuota: passare --min-date")
    start = min_date or min(existing)
    missing = []
    d = start
    while d <= end:
        if d not in existing:
            missing.append(d.isoformat())
        d += timedelta(days=1)
    return missing


def contiguous_ranges(days: list[str]) -> list[tuple[str, str]]:
    """Raggruppa giorni mancanti (ISO) in range contigui (start, end+1)."""
    if not days:
        return []
    ranges = []
    start = prev = date.fromisoformat(days[0])
    for ds in days[1:]:
        d = date.fromisoformat(ds)
        if d == prev + timedelta(days=1):
            prev = d
            continue
        ranges.append((start.isoformat(), (prev + timedelta(days=1)).isoformat()))
        start = prev = d
    ranges.append((start.isoformat(), (prev + timedelta(days=1)).isoformat()))
    return ranges


def _run(cmd: list[str], timeout: int, dry_run: bool) -> None:
    logger.info("Eseguo: " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True, timeout=timeout, cwd=str(PROJECT_ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db-path", type=Path, required=True)
    p.add_argument("--waveform-dir", type=Path, default=None,
                   help="Default: <data dir del db>/waveforms")
    p.add_argument("--cache-npz", type=Path, default=None,
                   help="Default: <data dir del db>/ccf_cache/ccf_6pairs_0.5_2.0Hz.npz")
    p.add_argument("--end", type=str, default=date.today().isoformat(),
                   help="Ultimo giorno da coprire (default: oggi)")
    p.add_argument("--min-date", type=str, default=None,
                   help="Inizio calendario se la tabella e' vuota")
    p.add_argument("--stations", nargs="*", default=DEFAULT_STATIONS)
    p.add_argument("--channels", nargs="*", default=["HHZ"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-download", action="store_true",
                   help="Non scaricare: assume i waveform gia' presenti")
    args = p.parse_args()

    data_dir = args.db_path.resolve().parent.parent  # .../data
    waveform_dir = args.waveform_dir or data_dir / "waveforms"
    cache_npz = args.cache_npz or data_dir / "ccf_cache" / "ccf_6pairs_0.5_2.0Hz.npz"

    end = date.fromisoformat(args.end)
    min_date = date.fromisoformat(args.min_date) if args.min_date else None
    missing = find_missing_days(args.db_path, end, min_date)
    if not missing:
        logger.info(f"Nessun buco: DB allineato a {end.isoformat()}")
        return
    ranges = contiguous_ranges(missing)
    logger.info(
        f"Buchi trovati: {len(missing)} giorni in {len(ranges)} range "
        f"({missing[0]} .. {missing[-1]})"
    )
    if args.dry_run:
        for s, e in ranges:
            logger.info(f"  range: {s} .. {e}")
        return

    for s, e in ranges:
        if not args.skip_download:
            _run(
                [sys.executable, "scripts/download_cf_waveforms.py",
                 "--stations", *args.stations,
                 "--channels", *args.channels,
                 "--start", f"{s}T00:00:00", "--end", f"{e}T00:00:00",
                 "--block-days", "1", "--workers", str(args.workers),
                 "--output-dir", str(waveform_dir)],
                timeout=args.timeout * 10, dry_run=False,
            )
        _run(
            [sys.executable, "scripts/run_dvv_pipeline.py",
             "--db-path", str(args.db_path),
             "--waveform-dirs", str(waveform_dir),
             "--cache-npz", str(cache_npz),
             "--start", s, "--end", (date.fromisoformat(e) - timedelta(days=1)).isoformat(),
             "--update-ml-view"],
            timeout=args.timeout * 20, dry_run=False,
        )
    logger.info("Backfill completato")


if __name__ == "__main__":
    main()
