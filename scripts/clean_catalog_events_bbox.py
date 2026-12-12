#!/usr/bin/env python3
"""Pulizia del catalogo eventi: rimozione AUDITATA degli eventi fuori bbox.

Audit 2026-12-11 (P0 qualita' dati): il DB reale conteneva 5246 eventi di cui
3892 (74%) FUORI dal bbox dei Campi Flegrei — catalogo NAZIONALE ingerito da
un CSV interim scaricato senza filtro geografico. Di questi, 48 con
magnitudine >= 3.5 inquinavano fino a 43 ore di Target_Allarme.

 Questo script rimuove le righe fuori bbox dalla tabella catalog_events:

- **classificazione a tre vie, stesso predicato SQL ovunque**: ``in_bbox``
  (coordinate presenti e dentro), ``fuori_bbox`` (coordinate presenti e
  fuori — SOLO queste vengono cancellate con --apply), ``null_coords``
  (latitude o longitude NULL: NON eliminabili senza verifica spaziale,
  contate e segnalate per revisione manuale);
- **DRY-RUN di default**: conta, riassume e scrive il report SENZA
  modificare;
- **audit PERSISTENTE prima di ogni cancellazione** (con --apply):
  backup completo CSV delle righe da rimuovere + sha256 del backup +
  report JSON con bbox effettivo, conteggi, elenco event_id — scritti e
  verificati PRIMA della DELETE;
- **ripristino verificabile**: ``--restore <backup.csv>`` re-inserisce le
  righe dal backup (idempotente sulla chiave event_id);
- il bbox e' la regola CANONICA di sync_ingv_catalog.resolve_bbox (stazioni
  C* + margine, fallback hardcoded) con confini INCLUSIVI (BETWEEN),
  identica a ingest, vista ML e load_catalog.

Precauzioni: il DB contiene il ground truth del training. Prima di --apply
ESEGUIRE il dry-run e conservarne il report; il backup CSV + sha256 sono la
prova e la procedura di ripristino di cio' che viene rimosso.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.sync_ingv_catalog import resolve_bbox  # noqa: E402  regola canonica
from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("clean_catalog_bbox")

REPORT_DIR = PROJECT_ROOT / "reports"

# Colonne della tabella catalog_events per il backup/restore completo
CATALOG_COLUMNS = [
    "event_id", "time", "latitude", "longitude", "depth_km", "mag_type",
    "magnitude", "event_location_name", "event_type",
]


def _in_bbox_sql(bbox: dict[str, float]) -> str:
    """Predicato SQL canonico 'dentro il bbox' (confini INCLUSIVI, NULL->fuori).

    Unica definizione usata da classificazione, DELETE e conteggi: la stessa
    semantica BETWEEN della vista ML e di load_catalog (audit P0 2026-12-11).
    Parametri float validati dalla regola canonica, mai input utente.
    """
    return (
        "latitude IS NOT NULL AND longitude IS NOT NULL "
        f"AND latitude BETWEEN {float(bbox['lat_min'])!r} AND {float(bbox['lat_max'])!r} "
        f"AND longitude BETWEEN {float(bbox['lon_min'])!r} AND {float(bbox['lon_max'])!r}"
    )


def _fuori_bbox_sql(bbox: dict[str, float]) -> str:
    """Predicato SQL 'fuori bbox' per la DELETE: SOLO coordinate presenti.

    Coordinate NULL NON sono cancellabili (non verificabili spazialmente):
    restano nel DB e vengono segnalate come ``null_coords`` nel report.
    Derivato esplicitamente dal predicato canonico per garantirne
    l'identicita' semantica.
    """
    return (
        "latitude IS NOT NULL AND longitude IS NOT NULL "
        f"AND NOT (latitude BETWEEN {float(bbox['lat_min'])!r} "
        f"AND {float(bbox['lat_max'])!r} "
        f"AND longitude BETWEEN {float(bbox['lon_min'])!r} "
        f"AND {float(bbox['lon_max'])!r})"
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze(db_path: Path) -> dict:
    """Classifica gli eventi (nessuna modifica) e prepara il report."""
    bbox = resolve_bbox(db_path)
    inside = _in_bbox_sql(bbox)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            f"""
            SELECT count(*),
                   count(*) FILTER (WHERE {inside}),
                   count(*) FILTER (WHERE latitude IS NULL
                                       OR longitude IS NULL)
            FROM catalog_events
            """
        ).fetchall()[0]
        totale, in_bbox, null_coords = int(row[0]), int(row[1]), int(row[2])
        fuori_bbox = totale - in_bbox - null_coords
        gravi_fuori = con.execute(
            f"SELECT count(*) FROM catalog_events "
            f"WHERE magnitude >= 3.5 AND ({_fuori_bbox_sql(bbox)})"
        ).fetchall()[0][0]
        per_mese = con.execute(
            f"""
            SELECT strftime(time, '%Y-%m') AS mese, count(*) AS n,
                   count(*) FILTER (WHERE magnitude >= 3.5) AS gravi
            FROM catalog_events WHERE {_fuori_bbox_sql(bbox)}
            GROUP BY 1 ORDER BY 1
            """
        ).df()
        campione = con.execute(
            f"""
            SELECT event_id, time, latitude, longitude, magnitude,
                   event_location_name
            FROM catalog_events WHERE {_fuori_bbox_sql(bbox)}
            ORDER BY magnitude DESC LIMIT 10
            """
        ).df()
        null_campione = con.execute(
            """
            SELECT event_id, time, magnitude
            FROM catalog_events
            WHERE latitude IS NULL OR longitude IS NULL
            ORDER BY time DESC LIMIT 10
            """
        ).df()
    finally:
        con.close()
    return {
        "db_path": str(db_path),
        "bbox": bbox,
        "totale_eventi": totale,
        "in_bbox": in_bbox,
        "fuori_bbox": fuori_bbox,
        "null_coords": null_coords,
        "gravi_fuori_bbox_mag3.5": int(gravi_fuori),
        "distribuzione_mensile_fuori_bbox": {
            str(row["mese"]): {"n": int(row["n"]), "gravi": int(row["gravi"])}
            for _, row in per_mese.iterrows()
        },
        "campione_top_magnitudo": campione.to_dict(orient="records"),
        "campione_null_coords": null_campione.to_dict(orient="records"),
    }


def _write_backup(db_path: Path, bbox: dict[str, float],
                  backup_path: Path) -> tuple[int, str]:
    """Backup COMPLETO delle righe che stanno per essere rimosse.

    Scritto e hashato PRIMA della DELETE: l'audit e' persistente anche se
    la cancellazione o il processo fallisse a meta'.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            f"SELECT {', '.join(CATALOG_COLUMNS)} FROM catalog_events "
            f"WHERE {_fuori_bbox_sql(bbox)}"
        ).df()
    finally:
        con.close()
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(backup_path, index=False)
    return len(df), _sha256_file(backup_path)


def apply(db_path: Path, backup_path: Path) -> dict:
    """Audit persistente -> DELETE -> esito. Restituisce i metadati dell'audit."""
    bbox = resolve_bbox(db_path)
    n_backup, backup_sha = _write_backup(db_path, bbox, backup_path)
    if n_backup == 0:
        return {
            "eliminati": 0, "rimasti_in_bbox": None,
            "backup_path": str(backup_path), "backup_sha256": backup_sha,
            "backup_righe": 0,
        }
    con = duckdb.connect(str(db_path), read_only=False)
    try:
        n_eliminati = con.execute(
            f"DELETE FROM catalog_events WHERE {_fuori_bbox_sql(bbox)}"
        ).fetchall()[0][0]
        con.commit()
        rimasti = con.execute(
            "SELECT count(*) FROM catalog_events"
        ).fetchall()[0][0]
    finally:
        con.close()
    # verifica: il backup deve contenere TUTTE le righe eliminate
    if int(n_eliminati) != n_backup:
        raise RuntimeError(
            f"INCOERENZA AUDIT: eliminate {n_eliminati} righe ma il backup ne "
            f"contiene {n_backup}: ripristinare da {backup_path} prima di "
            "qualsiasi altra operazione."
        )
    return {
        "eliminati": int(n_eliminati),
        "rimasti_in_bbox": int(rimasti),
        "backup_path": str(backup_path),
        "backup_sha256": backup_sha,
        "backup_righe": n_backup,
    }


def restore(db_path: Path, backup_csv: Path) -> int:
    """Ripristino VERIFICABILE dal backup: re-inserisce le righe rimosse.

    Idempotente sulla chiave event_id (ON CONFLICT DO NOTHING): rieseguirlo
    non duplica. Restituisce il numero di righe effettivamente re-inserite.
    """
    if not backup_csv.exists():
        logger.error(f"Backup non trovato: {backup_csv}")
        return -1
    df = pd.read_csv(backup_csv)
    con = duckdb.connect(str(db_path), read_only=False)
    try:
        con.register("df_backup", df)
        con.execute(
            """
            INSERT INTO catalog_events (
                event_id, time, latitude, longitude, depth_km, mag_type,
                magnitude, event_location_name, event_type
            )
            SELECT event_id, time, latitude, longitude, depth_km, mag_type,
                   magnitude, event_location_name, event_type
            FROM df_backup
            ON CONFLICT (event_id) DO NOTHING
            """
        )
        con.commit()
        n_ripristinati = con.execute(
            "SELECT count(*) FROM catalog_events"
        ).fetchall()[0][0]
    finally:
        try:
            con.unregister("df_backup")
        except duckdb.Error:  # register fallita: nulla da pulire
            pass
        con.close()
    logger.info(
        f"Ripristino da {backup_csv}: catalog_events ora contiene "
        f"{n_ripristinati} eventi."
    )
    return int(n_ripristinati)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path", type=Path,
        default=PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb",
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Esegui la cancellazione (default: DRY-RUN, solo report). "
             "Scrive SEMPRE il backup con sha256 prima della DELETE.",
    )
    parser.add_argument(
        "--restore", type=Path, default=None, metavar="BACKUP_CSV",
        help="Ripristina le righe rimosse dal backup CSV (idempotente)",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="Percorso del report JSON (default: "
             "reports/catalog_bbox_cleanup_<ts>.json)",
    )
    args = parser.parse_args(argv)

    if not args.db_path.exists():
        logger.error(f"Database non trovato: {args.db_path}")
        return 1

    if args.restore is not None:
        n = restore(args.db_path, args.restore)
        print(f"RIPRISTINO da {args.restore}: catalog_events = {n} eventi.")
        return 0 if n >= 0 else 1

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report = analyze(args.db_path)
    print(json.dumps(
        {k: v for k, v in report.items()
         if k not in ("campione_top_magnitudo", "campione_null_coords")},
        indent=2, ensure_ascii=False,
    ))
    print("Campione (top magnitudo, fuori bbox):")
    for row in report["campione_top_magnitudo"]:
        print("  ", row)
    if report["campione_null_coords"]:
        print("ATTENZIONE: eventi con coordinate NULL (NON eliminati, "
              "revisione manuale):")
        for row in report["campione_null_coords"]:
            print("  ", row)

    if not args.apply:
        print(
            f"\nDRY-RUN: nessuna modifica. Riesegui con --apply per eliminare "
            f"i {report['fuori_bbox']} eventi fuori bbox (backup automatico "
            "con sha256 prima della DELETE)."
        )
    else:
        backup_path = REPORT_DIR / f"catalog_bbox_backup_{ts}.csv"
        esito = apply(args.db_path, backup_path)
        report["apply"] = esito
        print(
            f"\nAPPLY: eliminati {esito['eliminati']} eventi fuori bbox "
            f"(backup: {esito['backup_path']}, sha256: "
            f"{esito['backup_sha256'][:16]}..., righe: {esito['backup_righe']}"
            f"); rimasti {esito['rimasti_in_bbox']}."
        )

    report_path = args.report or (REPORT_DIR / f"catalog_bbox_cleanup_{ts}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"Report di audit scritto in: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
