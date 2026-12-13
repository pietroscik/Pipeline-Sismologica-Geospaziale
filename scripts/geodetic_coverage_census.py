#!/usr/bin/env python3
"""D3-G.0 — Censimento delle coperture delle serie di stato crostale.

Primo passo della linea di ricerca D3-G (integrazione geodetico-sismologica
dei Campi Flegrei, aperta alla chiusura di D3-B.1/.2/.3): PRIMA di costruire
qualunque tabella temporale comune, questo script dichiara QUALI serie
esistono nel DB, con QUALI coperture (estremi, buchi, completezza) e quali
sovrapposizioni hanno tra loro e col catalogo sismico.

Scoperta che motiva il censimento (2026-12-12): le serie di stato crostale
presenti (raw_deltas, subsurface_dvv_*, dvv_decorrelation_*) coprono
~2026-09 -> 2026-12, mentre gli episodi sismici con b-value stimabile sono
2025-02, 2025-09 e 2026-08: l'analisi sincronizzata e' oggi IMPOSSIBILE
perche' le coperture non si intersecano. Questo censimento lo dichiara con
numeri verificabili invece di lasciarlo implicito.

Perimetro FASE A (nessuna acquisizione di dati nuovi, nessuna modifica al
contratto D1, alla vista ML o al consumer):
- inventario READ-ONLY delle tabelle temporali del DuckDB;
- per ogni tabella: righe, estremi, risoluzione inferita, completezza,
  buchi (numero e buco piu' lungo);
- intersezioni di copertura: catalogo sismico vs ogni serie (e, se fornito
  via --bvalue-csv, anche vs le finestre b-value stimate di D3-B);
- report JSON in reports/ (NON in Git) + sintesi a stdout.

RISERVA SEMANTICA (quarta revisione): la copertura temporale
continua usa l'ASSUNZIONE di validita' oraria [o, o+1h) del dato
puntuale. Regola esplicita e coerente, ma NON ancora dimostrata sulla
provenienza fisica delle serie del DB: la metrica e' quindi qualificata
STIMATA (campo *_STIMATA) e la verifica della semantica temporale
dell'acquisizione e' demandata a D3-G.1 (censimento provenienze).

Uso:
    python scripts/geodetic_coverage_census.py \\
        --db-path data/db/seismic_output.duckdb \\
        [--bvalue-csv reports/bvalue_sensitivity_72h.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.utils import setup_logger  # noqa: E402

logger = setup_logger("geodetic_coverage_census")

REPORT_DIR = PROJECT_ROOT / "reports"

# Tabelle da censire: serie di stato crostale + sismiche. Ordine stabile.
CENSUS_TABLES = [
    "raw_deltas",
    "deltas_spatial",
    "waveform_energy_hourly",
    "waveform_energy_robust_hourly",
    "subsurface_dvv_daily",
    "subsurface_dvv_pairs",
    "subsurface_regimes_daily",
    "dvv_decorrelation_daily",
    "dvv_decorrelation_daily_complete",
    "anomalies",
    "catalog_events",
]

# Colonne temporali candidate, in ordine di preferenza
TIME_COLUMN_CANDIDATES = [
    "time", "timestamp", "hour_ts", "reference_date", "day", "date",
    "arrival_iso",
]

# Nome canonico del catalogo sismico per le intersezioni
CATALOG_TABLE = "catalog_events"


def _find_time_column(con: duckdb.DuckDBPyConnection,
                      table: str) -> str | None:
    """Prima colonna temporale presente nella tabella (o None)."""
    cols = [r[0] for r in con.execute(
        f"SELECT column_name FROM information_schema.columns "
        f"WHERE table_name = '{table}'").fetchall()]
    for cand in TIME_COLUMN_CANDIDATES:
        if cand in cols:
            return cand
    return None


def _census_table(con: duckdb.DuckDBPyConnection,
                  table: str) -> dict | None:
    """Censimento di una tabella: righe, estremi, risoluzione, buchi.

    READ-ONLY: nessuna scrittura. Tabelle assenti o senza colonna temporale
    vengono dichiarate come tali (mai saltate in silenzio).
    """
    exists = con.execute(
        "SELECT count(*) FROM information_schema.tables "
        f"WHERE table_name = '{table}'").fetchall()[0][0]
    if not exists:
        return {"tabella": table, "stato": "ASSENTE_NEL_DB"}

    tcol = _find_time_column(con, table)
    if tcol is None:
        return {"tabella": table, "stato": "SENZA_COLONNA_TEMPORALE"}

    # AUDIT righe: totali, con timestamp NULL, distinti, duplicati
    n_total, n_con_ts, n_distinct = con.execute(
        f"SELECT count(*), count({tcol}), count(DISTINCT {tcol}) "
        f"FROM {table}").fetchall()[0]
    n_rows, t_min, t_max = con.execute(
        f"SELECT count({tcol}), min({tcol}), max({tcol}) FROM {table} "
        f"WHERE {tcol} IS NOT NULL").fetchall()[0]
    if t_min is None or n_rows == 0:
        return {"tabella": table, "colonna_temporale": tcol,
                "stato": "VUOTA", "righe_totali": int(n_total),
                "righe": int(n_rows),
                "righe_con_timestamp_null": int(n_total - n_con_ts)}

    # --- RISOLUZIONE inferita dalle DIFFERENZE tra timestamp distinti ---
    # (non dalla sola numerosita': una serie oraria sparsa con timestamp
    # irregolari NON deve essere classificata oraria per forzatura)
    distinct = con.execute(
        f"SELECT DISTINCT {tcol} FROM {table} WHERE {tcol} IS NOT NULL "
        f"ORDER BY 1").df()[tcol]
    diffs_h = (np.diff(pd.DatetimeIndex(distinct).to_numpy())
               / np.timedelta64(1, "h"))
    res_stats = None
    if len(diffs_h):
        dom, dom_count = Counter(np.round(diffs_h).astype(int)).most_common(1)[0]
        med = float(np.median(diffs_h))
        res_stats = {
            "intervallo_mediano_h": round(med, 2),
            "q25_h": round(float(np.percentile(diffs_h, 25)), 2),
            "q75_h": round(float(np.percentile(diffs_h, 75)), 2),
            "q90_h": round(float(np.percentile(diffs_h, 90)), 2),
            "intervallo_dominante_h": int(dom),
            "regolarita_pct": round(100.0 * dom_count / len(diffs_h), 2),
        }
        # classificazione ROBUSTA: dominante e mediana devono concordare;
        # altrimenti la serie e' dichiarata IRREGOLARE, non forzata
        if dom == 1 and abs(med - 1.0) <= 0.5:
            resolution, step = "oraria", "hour"
        elif dom == 24 and abs(med - 24.0) <= 6.0:
            resolution, step = "giornaliera", "day"
        else:
            resolution, step = "irregolare", None
    else:
        resolution, step = "non_determinabile", None

    # giorni con almeno un'osservazione: dai TIMESTAMP EFFETTIVI (valabili
    # per ogni risoluzione, incluse le irregolari: nessuna griglia forzata)
    giorni_oss = {pd.Timestamp(ts).normalize()
                  for ts in pd.DatetimeIndex(distinct).tolist()}
    lo = pd.Timestamp(t_min)
    hi = pd.Timestamp(t_max)
    base = {
        "tabella": table,
        "colonna_temporale": tcol,
        "stato": "OK",
        # AUDIT righe: totali vs con timestamp valido vs distinti
        "righe_totali": int(n_total),
        "righe": int(n_rows),
        "righe_con_timestamp_null": int(n_total - n_con_ts),
        "timestamp_distinti": int(n_distinct),
        "righe_duplicate_su_timestamp": int(n_con_ts - n_distinct),
        "primo_dato": str(lo),
        "ultimo_dato": str(hi),
        "risoluzione_inferita": resolution,
        "risoluzione_stats": res_stats,
        "giorni_osservati": int(len(giorni_oss)),
        "_giorni_osservati": giorni_oss,
        "_lo": lo,
        "_hi": hi,
    }

    # SERIE IRREGOLARI: le metriche su GRIGLIA REGOLARE (completezza,
    # buchi, passi attesi/con dati) NON sono valutabili: una serie senza
    # frequenza dominante NON riceve una griglia giornaliera per forza.
    # La copertura si misura sui timestamp effettivi (giorni osservati).
    if step is None:
        return {**base,
                "metriche_griglia": "non_valutabile_risoluzione_irregolare",
                "passi_attesi": None, "passi_con_dati": None,
                "pct_completezza": None, "n_buchi": None,
                "buco_piu_lungo_passi": None,
                "_step": "irregolare"}

    # griglia completa tra gli estremi -> completezza e buchi
    grid = con.execute(
        f"""
        WITH bounds AS (
            SELECT date_trunc('{step}',
                   (SELECT min({tcol}) FROM {table} WHERE {tcol} IS NOT NULL)) AS lo,
                   date_trunc('{step}',
                   (SELECT max({tcol}) FROM {table} WHERE {tcol} IS NOT NULL)) AS hi
        )
        SELECT g.ts
        FROM bounds b, generate_series(b.lo, b.hi, INTERVAL 1 {step}) AS g(ts)
        """
    ).df()
    data_ts = con.execute(
        f"SELECT DISTINCT date_trunc('{step}', {tcol}) AS ts FROM {table} "
        f"WHERE {tcol} IS NOT NULL").df()["ts"]
    in_grid = set(grid["ts"].tolist())
    with_data = set(data_ts.tolist()) & in_grid
    expected = len(in_grid)
    n_mancanti = expected - len(with_data)

    # buco piu' lungo: massima sequenza di passi mancanti CONSECUTIVI
    max_gap = 0
    cur_gap = 0
    for ts in sorted(in_grid):
        if ts in with_data:
            cur_gap = 0
        else:
            cur_gap += 1
            max_gap = max(max_gap, cur_gap)

    return {**base,
            "metriche_griglia": "valutata",
            # timestamp EFFETTIVI (non troncati all'ora): servono alla
            # metrica di copertura TEMPORALE CONTINUA (regola di validita'
            # esplicita) — solo per le serie orarie
            "_obs_effettivi": (
                sorted(pd.DatetimeIndex(distinct).tolist())
                if step == "hour" else None),
            "passi_attesi": expected,
            "passi_con_dati": int(len(with_data)),
            "pct_completezza": (round(100.0 * len(with_data) / expected, 2)
                                if expected else 0.0),
            "n_buchi": int(n_mancanti),
            "buco_piu_lungo_passi": int(max_gap),
            # campi PRIVATI (usati per le intersezioni effettive, esclusi
            # dal report JSON: iniziano con undescore)
            "_passi_osservati": with_data,
            "_step": step,
            "_lo": lo,
            "_hi": hi,
            }


def _overlap(a_lo, a_hi, b_lo, b_hi):
    """Giorni di sovrapposizione tra due intervalli (0 se disgiunti)."""
    lo = max(pd.Timestamp(a_lo), pd.Timestamp(b_lo))
    hi = min(pd.Timestamp(a_hi), pd.Timestamp(b_hi))
    if hi < lo:
        return 0, None, None
    days = float((hi - lo) / pd.Timedelta(days=1))
    return round(days, 2), str(lo), str(hi)


def census(db_path: Path, bvalue_csv: Path | None = None) -> dict:
    """Censimento completo + intersezioni. Nessuna scrittura sul DB."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tabelle = [_census_table(con, t) for t in CENSUS_TABLES]
        ok_tables = {t["tabella"]: t for t in tabelle if t.get("stato") == "OK"}
    finally:
        con.close()

    # --- intersezioni col catalogo sismico ------------------------------
    intersezioni = {}
    cat = ok_tables.get(CATALOG_TABLE)
    if cat:
        cat_days = cat["_giorni_osservati"]
        for name, t in ok_tables.items():
            if name == CATALOG_TABLE:
                continue
            # LIVELLO 1: sovrapposizione degli estremi (ENVELOPE). NON basta:
            # dichiara che le serie SI TOCCANO, non che osservano
            # gli stessi istanti.
            env_giorni, lo, hi = _overlap(
                cat["primo_dato"], cat["ultimo_dato"],
                t["primo_dato"], t["ultimo_dato"])
            # LIVELLO 2: intersezione dei GIORNI OSSERVATI (timestamp
            # effettivi, valabile per ogni risoluzione): giorni con
            # almeno un'osservazione in ENTRAMBE.
            intersezioni[name] = {
                "copertura_catalogo": [cat["primo_dato"], cat["ultimo_dato"]],
                "copertura_serie": [t["primo_dato"], t["ultimo_dato"]],
                "sovrapposizione_envelope_giorni": env_giorni,
                "intervallo_envelope_sovrapposto": [lo, hi] if env_giorni else None,
                "giorni_osservati_comuni": int(
                    len(cat_days & t["_giorni_osservati"])),
            }

    # --- intersezione con le finestre b-value stimate (D3-B, opzionale) -
    # INDIPENDENTE dal catalogo (il confronto CSV<->serie geodetiche non
    # richiede catalog_events). TRE livelli, con SEMANTICA SEPARATA per
    # tipo di copertura: (1) dentro envelope; (2) stima con osservazione
    # ALLO STESSO PASSO; (3) copertura della finestra [t-72h, t):
    #   * serie ORARIA: DUE metriche distinte — 'finestre_72h_copertura_bucket'
    #     (bucket intersecati con almeno un'osservazione) E
    #     'finestre_72h_copertura_temporale_continua_STIMATA' (copertura
    #     temporale con validita' ASSUNTA [o, o+1h)): MAI equiparate;
    #   * serie GIORNALIERA: 'finestre_con_tutti_i_giorni_osservati' =
    #     copertura GIORNALIERA CAMPIONATA (un campione per ciascun giorno
    #     NON equivale a copertura continua: campo SEMANTICAMENTE DISTINTO,
    #     mai chiamato '72h interamente coperte');
    #   * serie IRREGOLARE: livello 2 e 3 NON VALUTABILI (nessuna
    #     frequenza regolare su cui definirli).
    bvalue_intersezioni = {}
    if bvalue_csv is not None and bvalue_csv.exists():
        s = pd.read_csv(bvalue_csv, parse_dates=["timestamp"])
        # NORMALIZZAZIONE UTC (bug su dati reali 2026-12-12): i timestamp
        # del CSV b-value sono TZ-AWARE UTC (la griglia del modulo e'
        # obbligatoriamente tz-aware), mentre le serie del DB sono NAIVE-UTC
        # (convenzione TIMESTAMP DuckDB della pipeline). Il confronto diretto
        # sollevava TypeError: si normalizza il lato CSV a naive-UTC, la
        # STESSA convenzione interna usata da bvalue_series.compute_bvalue_rolling
        if getattr(s["timestamp"].dt, "tz", None) is not None:
            s = s.assign(
                timestamp=s["timestamp"].dt.tz_convert("UTC")
                .dt.tz_localize(None))
        ok = s[s["status"] == "ok"]
        for name, t in ok_tables.items():
            if name == CATALOG_TABLE:
                continue
            lo = pd.Timestamp(t["primo_dato"])
            hi = pd.Timestamp(t["ultimo_dato"])
            dentro_env = ok[(ok["timestamp"] >= lo) & (ok["timestamp"] <= hi)]
            step = t["_step"]

            if step == "irregolare":
                bvalue_intersezioni[name] = {
                    "finestre_b_ok_totali": int(len(ok)),
                    "finestre_b_ok_dentro_envelope": int(len(dentro_env)),
                    "stime_con_osservazione_allo_stesso_passo": None,
                    "copertura_finestra": "non_valutabile_risoluzione_irregolare",
                }
                continue

            passi = t["_passi_osservati"]
            n_stesso_passo = 0
            n_bucket_osservati = 0
            n_temporale_continua = 0
            n_finestra_giorni = 0
            giorni_per_finestra = []
            for ts in dentro_env["timestamp"]:
                # LIVELLO 2: osservazione geodetica al passo di t
                chiave = (ts.floor("h") if step == "hour"
                          else pd.Timestamp(ts).normalize())
                if chiave in passi:
                    n_stesso_passo += 1
                # LIVELLO 3: copertura della finestra CIVILE [t-72h, t).
                # Per le serie ORARIE sono calcolate DUE METRICHE con
                # semantiche DISTINTE, mai equiparate:
                #
                # (A) copertura dei BUCKET orari intersecati: ogni bucket
                #     orario intersecato dalla finestra (inclusi i
                #     PARZIALI ai bordi: 72 se t e' allineato, 73 se non lo
                #     e') contiene ALMENO un'osservazione. NB: semantica
                #     di BUCKET: un'osservazione alle 05:45 copre il bucket
                #     05:00 anche se la finestra richiede solo [05:00,
                #     05:30) — NON e' copertura temporale integrale.
                #
                # (B) copertura TEMPORALE CONTINUA STIMATA, con regola
                #     di validita' ESPLICITA ma ASSUNTA (non ancora
                #     dimostrata sulla provenienza): l'osservazione oraria
                #     un'osservazione al timestamp o rappresenta l'ora
                #     SEGUENTE, validita' [o, o+1h). La finestra [t-72h, t)
                #     e' coperta se e solo se l'unione degli intervalli di
                #     validita' la copre interamente (catena greedy):
                #     un'osservazione alle 05:45 NON copre la porzione
                #     [05:00, 05:30) della finestra.
                if step == "hour":
                    # METRICA (A): bucket intersecati osservati
                    primo = (ts - pd.Timedelta(hours=72)).floor("h")
                    ultimo = (ts - pd.Timedelta(nanoseconds=1)).floor("h")
                    buckets = pd.date_range(primo, ultimo, freq="h")
                    if all(b in passi for b in buckets):
                        n_bucket_osservati += 1
                    # METRICA (B): copertura temporale continua
                    inizio = ts - pd.Timedelta(hours=72)
                    coperta = False
                    cur = inizio
                    for o in t["_obs_effettivi"]:
                        if o >= ts:
                            break  # validita' oltre t non contribuisce
                        fine = o + pd.Timedelta(hours=1)
                        if o > cur:
                            break  # buco: la porzione [cur, o) resta scoperta
                        if fine > cur:
                            cur = fine
                        if cur >= ts:
                            coperta = True
                            break
                    if coperta:
                        n_temporale_continua += 1
                else:
                    # copertura GIORNALIERA CAMPIONATA: un campione per
                    # ciascun giorno della finestra (NON continua)
                    finestra = pd.date_range(
                        ts - pd.Timedelta(hours=72), ts, freq="h",
                        inclusive="left")
                    giorni_finestra = {
                        pd.Timestamp(f).normalize() for f in finestra}
                    n_oss = sum(1 for g in giorni_finestra if g in passi)
                    giorni_per_finestra.append(n_oss)
                    if n_oss == len(giorni_finestra):
                        n_finestra_giorni += 1

            voce = {
                "finestre_b_ok_totali": int(len(ok)),
                "finestre_b_ok_dentro_envelope": int(len(dentro_env)),
                "stime_con_osservazione_allo_stesso_passo": int(n_stesso_passo),
                "tipo_copertura_finestra": ("oraria" if step == "hour"
                                            else "giornaliera_campionata"),
            }
            if step == "hour":
                voce["finestre_72h_copertura_bucket"] = int(n_bucket_osservati)
                voce["finestre_72h_copertura_temporale_continua_STIMATA"] = int(
                    n_temporale_continua)
                voce["regola_validita_osservazione"] = (
                    "ASSUNZIONE NON DIMOSTRATA (da verificare sulla "
                    "provenienza in D3-G.1): un'osservazione oraria al "
                    "timestamp o rappresenta l'ora SEGUENTE, validita' "
                    "[o, o+1h). La copertura 'continua' e' STIMATA sotto "
                    "questa assunzione: NON una proprieta' fisica "
                    "dimostrata dell'acquisizione")
            else:
                voce["finestre_con_tutti_i_giorni_osservati"] = int(
                    n_finestra_giorni)
                voce["giorni_osservati_per_finestra_mediana"] = (
                    round(float(np.median(giorni_per_finestra)), 2)
                    if giorni_per_finestra else None)
            bvalue_intersezioni[name] = voce

    # il report JSON espone SOLO i campi pubblici: i campi privati (con
    # undescore: insiemi di passi osservati, usati per le intersezioni)
    # restano interni
    tabelle_pubbliche = [
        {k: v for k, v in t.items() if not k.startswith("_")}
        for t in tabelle
    ]
    return {
        "esperimento": "D3-G.0 — censimento coperture serie di stato crostale",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "db_path": str(db_path),
        "tabelle": tabelle_pubbliche,
        "intersezioni_con_catalogo": intersezioni,
        "intersezioni_con_bvalue": bvalue_intersezioni,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path", type=Path,
        default=PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb",
    )
    parser.add_argument(
        "--bvalue-csv", type=Path, default=None,
        help="CSV serie b-value (es. reports/bvalue_sensitivity_72h.csv): "
             "conta quante finestre OK cadono dentro ogni copertura",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Report JSON (default: reports/geodetic_coverage_census_<ts>.json)",
    )
    args = parser.parse_args(argv)

    if not args.db_path.exists():
        logger.error(f"Database non trovato: {args.db_path}")
        return 1

    # ERRORE ESPLICITO se l'utente ha chiesto il confronto b-value ma il
    # CSV non esiste: un report "apparentemente completo" senza la
    # verifica richiesta e' peggiore di un fallimento chiaro
    if args.bvalue_csv is not None and not args.bvalue_csv.exists():
        logger.error(
            f"--bvalue-csv richiesto ma il file non esiste: "
            f"{args.bvalue_csv}. Censimento NON eseguito: il confronto "
            "richiesto non puo' essere saltato in silenzio."
        )
        return 2

    report = census(args.db_path, args.bvalue_csv)

    # --- sintesi leggibile ----------------------------------------------
    print(f"{'tabella':<38} {'righe':>9} {'tsNULL':>7} {'dupl':>6} "
          f"{'risoluzione':<12} {'primo dato':<20} {'compl.%':>7} {'buco':>5}")
    for t in report["tabelle"]:
        if t["stato"] != "OK":
            print(f"{t['tabella']:<38} [{t['stato']}]")
            continue
        compl = (f"{t['pct_completezza']:>7}"
                 if t.get("pct_completezza") is not None else " n.v.")
        buco = (f"{t['buco_piu_lungo_passi']:>5}"
                if t.get("buco_piu_lungo_passi") is not None else " n.v.")
        print(f"{t['tabella']:<38} {t['righe']:>9} "
              f"{t['righe_con_timestamp_null']:>7} "
              f"{t['righe_duplicate_su_timestamp']:>6} "
              f"{t['risoluzione_inferita']:<12} "
              f"{t['primo_dato'][:19]:<20} {compl} {buco}")

    if report["intersezioni_con_catalogo"]:
        print("\nIntersezione col catalogo sismico "
              "(envelope vs OSSERVATO):")
        for name, i in report["intersezioni_con_catalogo"].items():
            print(f"  {name:<38} envelope {i['sovrapposizione_envelope_giorni']:>8}g "
                  f"| giorni OSSERVATI in comune: "
                  f"{i['giorni_osservati_comuni']}")
    if report["intersezioni_con_bvalue"]:
        print("\nFinestre b-value OK vs osservazioni geodetiche "
              "(semantica per tipo di copertura):")
        for name, i in report["intersezioni_con_bvalue"].items():
            riga = (f"  {name:<38} envelope {i['finestre_b_ok_dentro_envelope']:>5} | "
                    f"stesso passo "
                    f"{i['stime_con_osservazione_allo_stesso_passo']} | ")
            if i.get("copertura_finestra") == \
                    "non_valutabile_risoluzione_irregolare":
                riga += "finestra: NON VALUTABILE (serie irregolare)"
            elif i["tipo_copertura_finestra"] == "oraria":
                riga += (f"bucket {i['finestre_72h_copertura_bucket']} | "
                         f"temporale continua "
                         f"{i['finestre_72h_copertura_temporale_continua_STIMATA']}")
            else:
                riga += (f"giorni campionati (NON continua): "
                         f"{i['finestre_con_tutti_i_giorni_osservati']} "
                         f"finestre complete, mediana "
                         f"{i['giorni_osservati_per_finestra_mediana']} gg")
            print(riga + f" / {i['finestre_b_ok_totali']}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = args.output or (REPORT_DIR / f"geodetic_coverage_census_{ts}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=str), encoding="utf-8")
    print(f"\nReport di censimento scritto in: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
