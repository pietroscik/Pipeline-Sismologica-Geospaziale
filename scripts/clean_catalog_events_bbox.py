#!/usr/bin/env python3
"""Pulizia del catalogo eventi: rimozione AUDITATA degli eventi fuori bbox.

Audit 2026-12-11 (P0 qualita' dati): il DB reale conteneva 5246 eventi di cui
3892 (74%) FUORI dal bbox dei Campi Flegrei — catalogo NAZIONALE ingerito da
un CSV interim scaricato senza filtro geografico. Di questi, 48 con
magnitudine >= 3.5 inquinavano fino a 43 ore di Target_Allarme (la vista
aggregava catalog_events senza filtro spaziale).

 Questo script rimuove le righe fuori bbox dalla tabella catalog_events:
- DRY-RUN di default: conta, riassume e scrive il report SENZA modificare;
- ``--apply`` esegue la cancellazione (idempotente: rieseguirlo e' no-op);
- il report JSON (conteggi per anno-mese, eventi gravi rimossi, campione
  di event_id, bbox usato) finisce in reports/ — NON in Git.

Il bbox e' la regola CANONICA di sync_ingv_catalog.resolve_bbox (stazioni
C* + margine, fallback hardcoded): una sola implementazione geografica.

Precauzioni: il DB contiene il ground truth del training. Prima di --apply
ESEGUIRE il dry-run e conservarne il report; il report stesso e' la prova
di cio' che e' stato rimosso (provenienza, conteggi, campioni).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import duckdb  # noqa: E402

from scripts.sync_ingv_catalog import resolve_bbox  # noqa: E402  regola canonica
from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("clean_catalog_bbox")

REPORT_DIR = PROJECT_ROOT / "reports"


def _bbox_predicate(bbox: dict[str, float]) -> str:
    """Predicato SQL (parametri float validati, non input utente)."""
    return (
        f"latitude BETWEEN {float(bbox['lat_min'])!r} AND {float(bbox['lat_max'])!r} "
        f"AND longitude BETWEEN {float(bbox['lon_min'])!r} AND {float(bbox['lon_max'])!r}"
    )


def analyze(db_path: Path) -> dict:
    """Conta gli eventi fuori bbox e prepara il report (nessuna modifica)."""
    bbox = resolve_bbox(db_path)
    inside = _bbox_predicate(bbox)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        totale, in_bbox = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE {inside}) FROM catalog_events"
        ).fetchone()
        fuori = totale - in_bbox
        gravi_fuori = con.execute(
            f"SELECT count(*) FROM catalog_events "
            f"WHERE magnitude >= 3.5 AND NOT ({inside})"
        ).fetchone()[0]
        per_mese = con.execute(
            f"""
            SELECT strftime(time, '%Y-%m') AS mese, count(*) AS n,
                   count(*) FILTER (WHERE magnitude >= 3.5) AS gravi
            FROM catalog_events WHERE NOT ({inside})
            GROUP BY 1 ORDER BY 1
            """
        ).df()
        campione = con.execute(
            f"""
            SELECT event_id, time, latitude, longitude, magnitude,
                   event_location_name
            FROM catalog_events WHERE NOT ({inside})
            ORDER BY magnitude DESC LIMIT 10
            """
        ).df()
    finally:
        con.close()
    return {
        "db_path": str(db_path),
        "bbox": bbox,
        "totale_eventi": int(totale),
        "in_bbox": int(in_bbox),
        "fuori_bbox": int(fuori),
        "gravi_fuori_bbox_mag3.5": int(gravi_fuori),
        "distribuzione_mensile_fuori_bbox": {
            row["mese"]: {"n": int(row["n"]), "gravi": int(row["gravi"])}
            for _, row in per_mese.iterrows()
        },
        "campione_top_magnitudo": campione.to_dict(orient="records"),
    }


def apply(db_path: Path) -> dict:
    """Elimina le righe fuori bbox (idempotente) e restituisce l'esito."""
    bbox = resolve_bbox(db_path)
    inside = _bbox_predicate(bbox)
    con = duckdb.connect(str(db_path), read_only=False)
    try:
        n_eliminati = con.execute(
            f"DELETE FROM catalog_events WHERE NOT ({inside})"
        ).fetchone()[0]
        con.commit()
        rimasti = con.execute("SELECT count(*) FROM catalog_events").fetchone()[0]
    finally:
        con.close()
    return {"eliminati": int(n_eliminati), "rimasti_in_bbox": int(rimasti)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path", type=Path,
        default=PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb",
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Esegui la cancellazione (default: DRY-RUN, solo report)",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="Percorso del report JSON (default: reports/catalog_bbox_cleanup_<ts>.json)",
    )
    args = parser.parse_args(argv)

    if not args.db_path.exists():
        logger.error(f"Database non trovato: {args.db_path}")
        return 1

    report = analyze(args.db_path)
    print(json.dumps(
        {k: v for k, v in report.items() if k != "campione_top_magnitudo"},
        indent=2, ensure_ascii=False,
    ))
    print("Campione (top magnitudo, fuori bbox):")
    for row in report["campione_top_magnitudo"]:
        print("  ", row)

    if not args.apply:
        print(
            "\nDRY-RUN: nessuna modifica. Riesegui con --apply per eliminare "
            f"i {report['fuori_bbox']} eventi fuori bbox."
        )
    else:
        esito = apply(args.db_path)
        report["apply"] = esito
        print(f"\nAPPLY: eliminati {esito['eliminati']} eventi fuori bbox, "
              f"rimasti {esito['rimasti_in_bbox']}.")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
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
