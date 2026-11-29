#!/usr/bin/env python3
"""Sincronizzazione rapida del catalogo INGV in DuckDB.

Allinea `catalog_events` alla timeline delle waveform interrogando
fdsnws/event/1/query in blocchi semestrali con `format=text` (CSV
pipe-delimited): evita gli errori HTTP 413 (Request Entity Too Large)
delle query XML/QuakeML su intervalli lunghi.

Idempotente: l'INSERT deduplica sia su `event_id` sia sulla prossimita'
spazio-temporale (delta tempo <= 2.0 s E delta magnitudo <= 0.1).
"""

from __future__ import annotations

import argparse
import io
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
import requests

from scripts.download_cf_events import COLUMN_MAP
from scripts.utils import setup_logger

logger = setup_logger("sync_ingv_catalog")

FDSN_EVENT_URL = "https://webservices.ingv.it/fdsnws/event/1/query"

# Riquadro geografico di fallback (Campi Flegrei) se la tabella stations e'
# vuota o priva di stazioni flegree
FALLBACK_BBOX = {"lat_min": 40.628, "lat_max": 41.035,
                 "lon_min": 13.903, "lon_max": 14.347}
BBOX_MARGIN_DEG = 0.15
BLOCK_MONTHS = 6
MIN_MAGNITUDE = 0.1


def resolve_bbox(db_path: Path) -> dict[str, float]:
    """Riquadro dalle stazioni flegree (C*) con margine, o fallback."""
    if db_path.exists():
        try:
            con = duckdb.connect(str(db_path), read_only=True)
            row = con.execute(
                """
                SELECT MIN(latitude), MAX(latitude),
                       MIN(longitude), MAX(longitude)
                FROM stations WHERE station_code LIKE 'C%'
                """
            ).fetchone()
            con.close()
            if row and row[0] is not None and row[1] is not None:
                return {
                    "lat_min": float(row[0]) - BBOX_MARGIN_DEG,
                    "lat_max": float(row[1]) + BBOX_MARGIN_DEG,
                    "lon_min": float(row[2]) - BBOX_MARGIN_DEG,
                    "lon_max": float(row[3]) + BBOX_MARGIN_DEG,
                }
        except duckdb.Error as exc:
            logger.warning(f"bbox da stations non disponibile ({exc}): fallback")
    logger.info(f"bbox di fallback Campi Flegrei: {FALLBACK_BBOX}")
    return dict(FALLBACK_BBOX)


def fetch_events_block(
    start: datetime,
    end: datetime,
    bbox: dict[str, float],
    retries: int = 3,
) -> pd.DataFrame:
    """Scarica UN blocco semestrale in format=text e lo normalizza."""
    params = {
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "minlatitude": bbox["lat_min"],
        "maxlatitude": bbox["lat_max"],
        "minlongitude": bbox["lon_min"],
        "maxlongitude": bbox["lon_max"],
        "minmagnitude": MIN_MAGNITUDE,
        "format": "text",
    }
    for attempt in range(retries):
        try:
            resp = requests.get(FDSN_EVENT_URL, params=params, timeout=120)
            if resp.status_code == 204 or not resp.text.strip():
                return pd.DataFrame(columns=list(COLUMN_MAP.values()))
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            if attempt == retries - 1:
                logger.warning(f"Blocco {start.date()}..{end.date()}: {exc}")
                return pd.DataFrame(columns=list(COLUMN_MAP.values()))
            time.sleep(5 * (attempt + 1))
    else:  # pragma: no cover
        return pd.DataFrame(columns=list(COLUMN_MAP.values()))

    lines = [
        ln for ln in resp.text.splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    if not lines:
        return pd.DataFrame(columns=list(COLUMN_MAP.values()))
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)
    df = df.rename(columns={c.strip(): c for c in df.columns})
    df = df.rename(columns=COLUMN_MAP)
    missing = {"event_id", "time", "magnitude"} - set(df.columns)
    if missing:
        logger.warning(f"Blocco {start.date()}: colonne mancanti {missing}")
        return pd.DataFrame(columns=list(COLUMN_MAP.values()))
    keep = [c for c in COLUMN_MAP.values() if c in df.columns]
    df = df[keep].copy()
    df["time"] = pd.to_datetime(df["time"].str.strip(), errors="coerce")
    for col in ("latitude", "longitude", "depth_km", "magnitude"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["time", "magnitude"])
    return df


def upsert_catalog(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """INSERT deduplicato: event_id GIA' presente OPPURE evento prossimo.

    Prossimita': |EPOCH(c.time) - EPOCH(f.time)| <= 2.0 s E
    |c.magnitude - f.magnitude| <= 0.1 (stesso evento, id diverso).
    """
    if df.empty:
        return 0
    con.register("df_new_events", df)
    inserted = con.execute(
        """
        SELECT count(*) FROM df_new_events f
        WHERE NOT EXISTS (
                SELECT 1 FROM catalog_events c WHERE c.event_id = f.event_id
            )
          AND NOT EXISTS (
                SELECT 1 FROM catalog_events c
                WHERE ABS(EPOCH(c.time) - EPOCH(f.time)) <= 2.0
                  AND ABS(c.magnitude - f.magnitude) <= 0.1
            );
        """
    ).fetchone()[0]
    con.execute(
        """
        INSERT INTO catalog_events (
            event_id, time, latitude, longitude, depth_km,
            mag_type, magnitude, event_location_name, event_type
        )
        SELECT f.event_id, f.time, f.latitude, f.longitude, f.depth_km,
               f.mag_type, f.magnitude, f.event_location_name, f.event_type
        FROM df_new_events f
        WHERE NOT EXISTS (
                SELECT 1 FROM catalog_events c WHERE c.event_id = f.event_id
            )
          AND NOT EXISTS (
                SELECT 1 FROM catalog_events c
                WHERE ABS(EPOCH(c.time) - EPOCH(f.time)) <= 2.0
                  AND ABS(c.magnitude - f.magnitude) <= 0.1
            );
        """
    )
    con.unregister("df_new_events")
    return int(inserted)


def sync_catalog(
    db_path: Path,
    start: str,
    end: str,
    source_type: Optional[str] = None,
) -> int:
    """Sincronizza il catalogo su [start, end] a blocchi semestrali."""
    bbox = resolve_bbox(db_path)
    logger.info(
        "bbox: lat [{lat_min:.3f}, {lat_max:.3f}] lon [{lon_min:.3f}, {lon_max:.3f}]"
        .format(**bbox)
    )
    start_dt = pd.Timestamp(start).to_pydatetime()
    end_dt = pd.Timestamp(end).to_pydatetime() + timedelta(days=1)

    con = duckdb.connect(str(db_path))
    # Schema garantito anche su DB appena creato (usi standalone del tool)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS catalog_events (
            event_id VARCHAR PRIMARY KEY,
            time TIMESTAMP, latitude DOUBLE, longitude DOUBLE, depth_km DOUBLE,
            mag_type VARCHAR, magnitude DOUBLE,
            event_location_name VARCHAR, event_type VARCHAR
        );
        """
    )
    total_new = 0
    block_start = start_dt
    while block_start < end_dt:
        block_end = min(
            block_start + pd.DateOffset(months=BLOCK_MONTHS).to_pydatetime(),
            end_dt,
        )
        df = fetch_events_block(block_start, block_end, bbox)
        n_new = upsert_catalog(con, df) if not df.empty else 0
        logger.info(
            f"Blocco {block_start.date()}..{block_end.date()}: "
            f"{len(df)} eventi scaricati, {n_new} nuovi inseriti"
        )
        total_new += n_new
        block_start = block_end

    n_tot = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
    con.close()
    logger.info(f"Catalogo sincronizzato: {total_new} nuovi, {n_tot} totali")
    return total_new


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sincronizza catalog_events INGV <-> timeline waveform"
    )
    parser.add_argument("--db-path", type=Path,
                        default=Path("data/db/seismic_output.duckdb"))
    parser.add_argument("--start", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--source-type", type=str, default=None,
                        help="Note sulla sorgente (opzionale)")
    args = parser.parse_args()
    sync_catalog(args.db_path, args.start, args.end, args.source_type)


if __name__ == "__main__":
    main()
