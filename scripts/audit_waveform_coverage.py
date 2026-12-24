#!/usr/bin/env python3
"""Audit di copertura dei waveform MiniSEED rispetto al DB DuckDB.

Per ogni file .mseed nelle waveform dir (pattern
``{YYYYMMDD}T..._{NET}_{STA}_{CHAN}.mseed``) determina se il giorno/stazione
risulta tracciato nel DB (waveform_energy_hourly, subsurface_dvv_pairs) e
nella cache CCF (.npz), e produce un report CSV con dimensione per verdict:

- ``covered``: giorno presente in subsurface_dvv_daily E (se presente la cache
  CCF) giorno nella cache CCF -> il dv/v e' stato derivato, il seed e'
  ridondante ai fini analitici
- ``partial``: alcuni giorni/stazioni mancano nel DB o in cache -> NON
  cancellare, il buco compromette l'integrita' della serie
- ``orphan``: nessun riferimento nel DB -> mai processato

Default dry-run: stampa solo il report. Con ``--delete-covered`` cancella
fisicamente solo i file ``covered`` (dopo aver chiuso ogni connessione DuckDB).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("waveform_audit")


def _parse_mseed_name(path: Path) -> tuple[str, str, str] | None:
    """Estrae (day YYYYMMDD, station, channel) dal nome file, o None."""
    parts = path.stem.split("_")
    if len(parts) < 4:
        return None
    day = parts[0].split("T", 1)[0]
    if len(day) != 8 or not day.isdigit():
        return None
    return day, parts[2], parts[3]


def _db_coverage(db_path: Path) -> tuple[set[str], set[tuple[str, str, str]], set[str]]:
    """Ritorna (giorni dv/v, (giorno, stazione, canale) in energy_hourly, giorni cache CCF)."""
    con = duckdb.connect(str(db_path), read_only=True)
    dvv_days: set[str] = set()
    energy: set[tuple[str, str, str]] = set()
    try:
        dvv_days = {
            r[0].strftime("%Y%m%d")
            for r in con.execute(
                "SELECT DISTINCT date FROM subsurface_dvv_daily"
            ).fetchall()
        }
    except duckdb.Error:
        logger.warning("Tabella subsurface_dvv_daily assente nel DB")
    try:
        energy = {
            (r[0].strftime("%Y%m%d"), r[1], r[2])
            for r in con.execute(
                "SELECT DISTINCT CAST(hour AS DATE), station_code, channel "
                "FROM waveform_energy_hourly"
            ).fetchall()
        }
    except duckdb.Error:
        logger.warning("Tabella waveform_energy_hourly assente nel DB")
    con.close()
    return dvv_days, energy, set()


def _ccf_days(cache_npz: Path | None) -> set[str]:
    if cache_npz is None or not Path(cache_npz).exists():
        return set()
    with np.load(cache_npz, allow_pickle=False) as z:
        return {str(d) for d in z["days"]}


def audit(
    db_path: Path,
    waveform_dirs: list[Path],
    ccf_cache: Path | None,
    out_csv: Path,
    require_energy: bool = False,
    surf_cache: Path | None = None,
) -> pd.DataFrame:
    dvv_days, energy, _ = _db_coverage(db_path)
    ccf = _ccf_days(ccf_cache)
    surf = _ccf_days(surf_cache)

    rows = []
    for d in waveform_dirs:
        for f in Path(d).rglob("*.mseed"):
            parsed = _parse_mseed_name(f)
            if parsed is None:
                continue
            day, sta, chan = parsed
            size = f.stat().st_size
            in_dvv = day in dvv_days
            in_energy = (day, sta, chan) in energy
            in_ccf = (not ccf) or (day in ccf)
            # anti-regressione: con surf_cache fornita, covered richiede il
            # giorno in ENTRAMBE le bande (deep+surf), altrimenti i waveform
            # cancellati non sono ricostruibili per la banda superficiale
            in_surf = (not surf) or (day in surf)
            # energy vincola solo se richiesto esplicitamente: la tabella
            # contiene spesso solo i dayrun recenti, non tutta la storia
            energy_ok = (not require_energy) or in_energy or not energy
            if in_dvv and in_ccf and in_surf and energy_ok:
                verdict = "covered"
            elif in_dvv or in_energy or (ccf and day in ccf):
                verdict = "partial"
            else:
                verdict = "orphan"
            rows.append(
                dict(file=str(f), day=day, station=sta, channel=chan,
                     size_bytes=size, in_dvv=in_dvv, in_energy=in_energy,
                     in_ccf_cache=day in ccf if ccf else None, verdict=verdict)
            )

    df = pd.DataFrame(rows)
    if df.empty:
        logger.warning("Nessun file .mseed trovato nelle waveform dir")
        return df
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    gb = 1024**3
    summary = df.groupby("verdict")["size_bytes"].agg(["count", "sum"])
    for verdict, row in summary.iterrows():
        logger.info(
            f"{verdict}: {int(row['count'])} file, {row['sum'] / gb:.2f} GB"
        )
    logger.info(f"Report CSV: {out_csv} ({len(df)} file totali)")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db-path", type=Path, required=True)
    p.add_argument("--waveform-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--ccf-cache", type=Path, default=None)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--surf-cache", type=Path, default=None,
                   help="Cache CCF banda superficiale: se data, covered richiede il giorno anche li")
    p.add_argument("--require-energy", action="store_true",
                   help="Richiede anche la riga in waveform_energy_hourly per il verdict covered")
    p.add_argument("--delete-covered", action="store_true",
                   help="Cancella fisicamente solo i file con verdict=covered")
    args = p.parse_args()

    df = audit(args.db_path, args.waveform_dirs, args.ccf_cache, args.out_csv,
               require_energy=args.require_energy, surf_cache=args.surf_cache)
    if args.delete_covered and not df.empty:
        covered = df[df["verdict"] == "covered"]["file"]
        for f in covered:
            try:
                os.remove(f)
            except OSError as exc:
                logger.warning(f"Cancellazione fallita {f}: {exc}")
        logger.info(f"Cancellati {len(covered)} file covered")


if __name__ == "__main__":
    main()
