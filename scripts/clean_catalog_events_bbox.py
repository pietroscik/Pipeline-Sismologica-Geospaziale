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
- **integrita' operativa della cancellazione (--apply)**, in ordine:
  1. UNA connessione, UNA transazione: il set degli ``event_id`` da
     eliminare viene **congelato** leggendo le righe dentro la transazione;
  2. backup COMPLETO CSV delle righe congelate + sha256;
  3. **manifesto JSON persistito e VERIFICATO PRIMA della DELETE**:
     bbox effettivo, conteggi, elenco event_id, percorso e sha256 del
     backup (se il processo si interrompe, il manifesto esiste gia');
  4. DELETE dell'**esatto set congelato** (``event_id IN (df_frozen)``),
     verifica del numero di righe PRIMA del commit: mismatch -> ROLLBACK;
- **ripristino verificabile** (``--restore <manifesto.json>``):
  verifica sha256 del backup rispetto al manifesto, schema e coerenza
  degli event_id, NON ignora conflitti con righe gia' presenti ma di
  contenuto DIFFERENTE (rifiuto esplicito); le righe gia' presenti e
  identiche sono saltate senza duplicazione (idempotenza vera);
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

# Tolleranza per il confronto di contenuto tra backup e DB (float DOUBLE)
_FLOAT_TOL = 1e-9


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
    """Predicato SQL 'fuori bbox' per la selezione da rimuovere: SOLO
    coordinate presenti. Coordinate NULL NON sono cancellabili (non
    verificabili spazialmente): restano nel DB e vengono segnalate come
    ``null_coords`` nel report. Derivato esplicitamente dal predicato
    canonico per garantirne l'identicita' semantica.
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


def _write_and_verify_manifest(manifest_path: Path, manifest: dict) -> None:
    """Persiste il manifesto e LO RIVERIFICA leggendolo dal disco.

    Il manifesto e' l'audit PERSISTENTE dell'operazione: deve esistere e
    essere integro PRIMA che qualsiasi riga venga cancellata. La verifica
    include il re-hash del backup: se il file e' illeggibile o alterato,
    l'operazione si ferma qui (la DELETE non parte).
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    # VERIFICA dal disco (non dalla memoria): il manifesto scritto deve
    # essere leggibile e coerente col backup
    riletto = json.loads(manifest_path.read_text(encoding="utf-8"))
    if riletto.get("backup_sha256") != manifest["backup_sha256"]:
        raise RuntimeError("Manifesto incoerente dopo la scrittura: abort")
    backup_path = Path(riletto["backup_path"])
    if not backup_path.exists():
        raise RuntimeError(f"Backup assente al momento della verifica: {backup_path}")
    if _sha256_file(backup_path) != manifest["backup_sha256"]:
        raise RuntimeError(
            "sha256 del backup NON corrisponde al manifesto: abort PRIMA "
            "della DELETE (backup alterato o non persistito)"
        )


def _delete_frozen(con: duckdb.DuckDBPyConnection,
                   frozen: pd.DataFrame) -> int:
    """DELETE dell'ESATTO set congelato di event_id (transazione aperta).

    Funzione separata per essere testabile: il test simula una cancellazione
    parziale e verifica il ROLLBACK.
    """
    con.register("df_frozen", frozen[["event_id"]])
    n = con.execute(
        "DELETE FROM catalog_events "
        "WHERE event_id IN (SELECT event_id FROM df_frozen)"
    ).fetchall()[0][0]
    con.unregister("df_frozen")
    return int(n)


def _count(con: duckdb.DuckDBPyConnection) -> int:
    return int(con.execute(
        "SELECT count(*) FROM catalog_events").fetchall()[0][0])


def apply(db_path: Path, backup_path: Path, manifest_path: Path) -> dict:
    """Integrita' operativa completa: congelamento -> backup+sha256 ->
    manifesto PERSISTITO e VERIFICATO -> DELETE del set congelato ->
    verifica PRIMA del commit -> esito.

    Tutto su UNA connessione dentro UNA transazione: il set delle righe da
    eliminare e' congelato leggendolo NELLA transazione, quindi nessuna
    modifica concorrente puo' far divergere backup e DELETE. Un mismatch
    del conteggio (cancellazione parziale) provoca il ROLLBACK: il DB resta
    intatto e il manifest+backup restano come prova dell'operazione.
    """
    bbox = resolve_bbox(db_path)
    con = duckdb.connect(str(db_path), read_only=False)
    esito = {
        "eliminati": 0, "rimasti": None, "backup_path": str(backup_path),
        "backup_sha256": None, "backup_righe": 0,
        "manifest_path": str(manifest_path),
    }
    con.execute("BEGIN TRANSACTION")
    try:
        # SET CONGELATO: letto DENTRO la transazione su questa connessione
        frozen = con.execute(
            f"SELECT {', '.join(CATALOG_COLUMNS)} FROM catalog_events "
            f"WHERE {_fuori_bbox_sql(bbox)}"
        ).df()
        esito["backup_righe"] = len(frozen)
        if frozen.empty:
            con.execute("COMMIT")
            esito["rimasti"] = _count(con)
            esito["backup_sha256"] = _sha256_file(backup_path) \
                if backup_path.exists() else None
            return esito
        # backup COMPLETO del set congelato + sha256
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        frozen.to_csv(backup_path, index=False)
        esito["backup_sha256"] = _sha256_file(backup_path)
        # MANIFESTO persistito e VERIFICATO prima della DELETE
        _write_and_verify_manifest(manifest_path, {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "db_path": str(db_path),
            "bbox": bbox,
            "conteggi": {
                "righe_da_eliminare": int(len(frozen)),
                "colonne_backup": CATALOG_COLUMNS,
            },
            "event_id_da_eliminare": sorted(frozen["event_id"].tolist()),
            "backup_path": str(backup_path),
            "backup_sha256": esito["backup_sha256"],
            "fase": "manifesto-persistito-prima-della-delete",
        })
        # DELETE dell'esatto set congelato, verificata PRIMA del commit
        n_eliminati = _delete_frozen(con, frozen)
        if n_eliminati != len(frozen):
            raise RuntimeError(
                f"CANCELLAZIONE PARZIALE ({n_eliminati}/{len(frozen)}): "
                "ROLLBACK. Il DB resta intatto; backup e manifesto sono "
                f"disponibili ({backup_path}, {manifest_path})."
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    esito["eliminati"] = int(len(frozen))
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        esito["rimasti"] = _count(con)
    finally:
        con.close()
    return esito


def _normalize_row(row: dict) -> dict:
    """Normalizza una riga per il confronto di contenuto (backup vs DB)."""
    out = {}
    for col in CATALOG_COLUMNS:
        v = row.get(col)
        if pd.isna(v):
            out[col] = None
        elif col == "time":
            out[col] = pd.Timestamp(v).isoformat()
        elif col in ("latitude", "longitude", "depth_km", "magnitude"):
            out[col] = round(float(v), 6)
        else:
            out[col] = str(v)
    return out


def _rows_equal(a: dict, b: dict) -> bool:
    """Confronto di contenuto colonna per colonna (float con tolleranza)."""
    for col in CATALOG_COLUMNS:
        va, vb = a.get(col), b.get(col)
        if va is None or vb is None:
            if va is not vb:
                return False
            continue
        if col in ("latitude", "longitude", "depth_km", "magnitude"):
            if abs(float(va) - float(vb)) > _FLOAT_TOL:
                return False
        elif col == "time":
            if pd.Timestamp(va) != pd.Timestamp(vb):
                return False
        elif str(va) != str(vb):
            return False
    return True


def restore(db_path: Path, manifest_path: Path) -> dict:
    """Ripristino VERIFICABILE dal manifesto: sha256 del backup, schema,
    coerenza event_id, nessun conflitto silenzioso con contenuto diverso.

    Esiti possibili (dizionario con ``stato``):
    - ``ok``: righe mancanti re-inserite, righe presenti e IDENTICHE
      saltate senza duplicazione (idempotenza vera);
    - ``backup_alterato``: sha256 del backup != sha256 del manifesto;
    - ``backup_incoerente``: schema o event_id non corrispondenti;
    - ``conflitto_contenuto``: un event_id esiste nel DB con contenuto
      DIVERSO dal backup -> RIFIUTO esplicito (nessuna sovrascrittura, il
      conflitto va risolto manualmente).
    """
    if not manifest_path.exists():
        logger.error(f"Manifesto non trovato: {manifest_path}")
        return {"stato": "manifesto_assente", "inseriti": 0,
                "saltati_identici": 0, "conflitti": []}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    backup_path = Path(manifest["backup_path"])
    if not backup_path.exists():
        return {"stato": "backup_assente", "inseriti": 0,
                "saltati_identici": 0, "conflitti": [],
                "backup": str(backup_path)}

    # 1. integrita' del backup: sha256 rispetto al manifesto
    sha = _sha256_file(backup_path)
    if sha != manifest["backup_sha256"]:
        logger.error(
            f"Backup ALTERATO ({backup_path}): sha256 attuale {sha} != "
            f"manifesto {manifest['backup_sha256']}. Ripristino RIFIUTATO."
        )
        return {"stato": "backup_alterato", "inseriti": 0,
                "saltati_identici": 0, "conflitti": [],
                "backup": str(backup_path)}

    # 2. schema e coerenza degli event_id col manifesto
    df = pd.read_csv(backup_path)
    mancanti_schema = [c for c in CATALOG_COLUMNS if c not in df.columns]
    if mancanti_schema:
        return {"stato": "backup_incoerente", "inseriti": 0,
                "saltati_identici": 0, "conflitti": [],
                "colonne_mancanti": mancanti_schema}
    id_backup = set(df["event_id"].tolist())
    id_manifesto = set(manifest["event_id_da_eliminare"])
    if id_backup != id_manifesto:
        return {"stato": "backup_incoerente", "inseriti": 0,
                "saltati_identici": 0, "conflitti": [],
                "solo_nel_backup": sorted(id_backup - id_manifesto),
                "solo_nel_manifesto": sorted(id_manifesto - id_backup)}

    # 3. conflitti con contenuto DIVERSO: mai sovrascrivere silenziosamente
    con = duckdb.connect(str(db_path), read_only=False)
    try:
        con.register("df_ids", df[["event_id"]])
        esistenti = con.execute(
            f"SELECT {', '.join(CATALOG_COLUMNS)} FROM catalog_events "
            "WHERE event_id IN (SELECT event_id FROM df_ids)"
        ).df()
        con.unregister("df_ids")
        righe_backup = {r["event_id"]: _normalize_row(r)
                        for _, r in df.iterrows()}
        conflitti = []
        for _, row in esistenti.iterrows():
            eid = row["event_id"]
            if not _rows_equal(righe_backup[eid], _normalize_row(row.to_dict())):
                conflitti.append(eid)
        if conflitti:
            logger.error(
                f"CONFLITTO di contenuto su {sorted(conflitti)}: riga(i) gia' "
                "presente nel DB con contenuto DIVERSO dal backup. "
                "Ripristino RIFIUTATO (nessuna sovrascrittura)."
            )
            return {"stato": "conflitto_contenuto", "inseriti": 0,
                    "saltati_identici": 0, "conflitti": sorted(conflitti)}

        # 4. inserimento delle sole righe MANCANTI (idempotente: le
        # presenti-identiche non duplicano e non vengono toccate)
        da_inserire = (
            df[~df["event_id"].isin(esistenti["event_id"])]
            if len(esistenti) else df
        )
        if len(da_inserire):
            con.register("df_restore", da_inserire[CATALOG_COLUMNS])
            con.execute(
                """
                INSERT INTO catalog_events (
                    event_id, time, latitude, longitude, depth_km, mag_type,
                    magnitude, event_location_name, event_type
                )
                SELECT event_id, time, latitude, longitude, depth_km, mag_type,
                       magnitude, event_location_name, event_type
                FROM df_restore
                ON CONFLICT (event_id) DO NOTHING
                """
            )
            con.unregister("df_restore")
        con.commit()
        n_tot = _count(con)
    finally:
        con.close()
    return {
        "stato": "ok",
        "inseriti": int(len(da_inserire)),
        "saltati_identici": int(len(esistenti)),
        "totale_eventi": n_tot,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path", type=Path,
        default=PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb",
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Esegui la cancellazione (default: DRY-RUN, solo report). "
             "Backup + sha256 + MANIFESTO persistiti e VERIFICATI prima "
             "della DELETE, in transazione unica.",
    )
    parser.add_argument(
        "--restore", type=Path, default=None, metavar="MANIFESTO_JSON",
        help="Ripristina le righe rimosse partendo dal MANIFESTO json "
             "(verifica sha256 del backup, schema, event_id e conflitti)",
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
        esito = restore(args.db_path, args.restore)
        print(f"RIPRISTINO da {args.restore}: {json.dumps(esito, default=str)}")
        return 0 if esito["stato"] == "ok" else 2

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
            f"i {report['fuori_bbox']} eventi fuori bbox (backup + sha256 + "
            "manifesto persistiti e VERIFICATI prima della DELETE, in "
            "transazione unica)."
        )
    else:
        backup_path = REPORT_DIR / f"catalog_bbox_backup_{ts}.csv"
        manifest_path = REPORT_DIR / f"catalog_bbox_manifest_{ts}.json"
        esito = apply(args.db_path, backup_path, manifest_path)
        report["apply"] = esito
        print(
            f"\nAPPLY: eliminati {esito['eliminati']} eventi fuori bbox "
            f"(backup: {esito['backup_path']}, sha256: "
            f"{str(esito['backup_sha256'])[:16]}..., righe: "
            f"{esito['backup_righe']}; manifesto: "
            f"{esito['manifest_path']}); rimasti {esito['rimasti']}."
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
