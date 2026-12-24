#!/usr/bin/env python3
"""Orchestratore della pipeline dv/v: cache CCF -> dv/v di rete -> DuckDB.

Uso tipico (dati reali in runs/real_ingv, cache SSD locale di Colab):
    python scripts/run_dvv_pipeline.py \
        --waveform-dirs runs/real_ingv/waveforms /content/tmp_waveforms \
        --freq-min 0.5 --freq-max 2.0 \
        --coda-min 8.0 --coda-max 20.0 \
        --update-ml-view

Con --update-ml-view la vista ml_features_ready_view viene estesa in modo
sicuro (ispezione della definizione via duckdb_views()) con le colonne
dv/v in LEFT JOIN su date. Le feature sono causali per costruzione
(calcolate in src/interferometry/dvv.py con finestre PASSATE).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import duckdb
import pandas as pd

from scripts.utils import setup_logger
from src.interferometry.dvv import (
    BASELINE_DAYS,
    CHAN,
    MAX_LAG_SEC,
    PAIRS,
    TARGET_FS,
    compute_network_dvv,
    compute_or_update_ccf_cache,
)

logger = setup_logger("run_dvv_pipeline")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb"
DEFAULT_REPORTS = PROJECT_ROOT / "runs" / "real_ingv" / "reports"

DVV_VIEW_COLUMNS = (
    "dv_v_med", "dv_v_iqr", "dv_v_grad_5d", "dv_v_zscore",
    "cc_med", "n_pairs", "is_baseline",
)


def save_dvv_tables(
    db_path: Path, df_net: pd.DataFrame, df_pairs: pd.DataFrame
) -> None:
    """Upsert idempotente delle tabelle dv/v (PK date / date+pair)."""
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS subsurface_dvv_daily (
            date TIMESTAMP PRIMARY KEY,
            is_baseline BOOLEAN,
            dv_v_med DOUBLE, dv_v_q25 DOUBLE, dv_v_q75 DOUBLE, dv_v_iqr DOUBLE,
            cc_med DOUBLE, n_pairs INTEGER,
            dv_v_grad_5d DOUBLE, dv_v_zscore DOUBLE
        );
        CREATE TABLE IF NOT EXISTS subsurface_dvv_pairs (
            date TIMESTAMP, pair VARCHAR,
            dv_v DOUBLE, cc DOUBLE,
            PRIMARY KEY (date, pair)
        );
        """
    )
    con.register("df_net", df_net)
    con.execute(
        """
        INSERT INTO subsurface_dvv_daily (
            date, is_baseline, dv_v_med, dv_v_q25, dv_v_q75, dv_v_iqr,
            cc_med, n_pairs, dv_v_grad_5d, dv_v_zscore
        )
        SELECT date, is_baseline, dv_v_med, dv_v_q25, dv_v_q75, dv_v_iqr,
               cc_med, n_pairs, dv_v_grad_5d, dv_v_zscore
        FROM df_net
        ON CONFLICT (date) DO UPDATE SET
            is_baseline = EXCLUDED.is_baseline,
            dv_v_med = EXCLUDED.dv_v_med,
            dv_v_q25 = EXCLUDED.dv_v_q25, dv_v_q75 = EXCLUDED.dv_v_q75,
            dv_v_iqr = EXCLUDED.dv_v_iqr, cc_med = EXCLUDED.cc_med,
            n_pairs = EXCLUDED.n_pairs,
            dv_v_grad_5d = EXCLUDED.dv_v_grad_5d,
            dv_v_zscore = EXCLUDED.dv_v_zscore;
        """
    )
    con.unregister("df_net")

    con.register("df_pairs", df_pairs)
    con.execute(
        """
        INSERT INTO subsurface_dvv_pairs (date, pair, dv_v, cc)
        SELECT date, pair, dv_v, cc FROM df_pairs
        ON CONFLICT (date, pair) DO UPDATE SET
            dv_v = EXCLUDED.dv_v, cc = EXCLUDED.cc;
        """
    )
    con.unregister("df_pairs")
    con.close()
    logger.info(
        f"Tabelle dv/v aggiornate: {len(df_net)} giorni, {len(df_pairs)} righe coppie"
    )


def update_ml_view(db_path: Path) -> None:
    """Estende ml_features_ready_view con le colonne dv/v (LEFT JOIN su date).

    Modalita' sicura: la definizione SQL esistente viene ispezionata via
    duckdb_views(), ricreata sotto nome temporaneo e la vista originale viene
    rimpiazzata da un wrapper con LEFT JOIN. Se la vista e' gia' estesa
    (colonna dv_v_med presente) l'operazione e' un no-op.
    """
    con = duckdb.connect(str(db_path))
    cols = [
        r[0] for r in con.execute(
            "DESCRIBE ml_features_ready_view"
        ).fetchall()
    ]
    if "dv_v_med" in cols:
        logger.info("ml_features_ready_view gia' estesa con le colonne dv/v: no-op")
        con.close()
        return

    row = con.execute(
        "SELECT sql FROM duckdb_views() WHERE view_name = 'ml_features_ready_view'"
    ).fetchone()
    if row is None or not row[0]:
        logger.warning("ml_features_ready_view non trovata: niente da estendere")
        con.close()
        return
    original_sql: str = row[0]

    # Body inline (auto-consistente): il wrapper NON deve referenziare viste
    # temporanee, perche' DuckDB risolve i view lazy al DESCRIBE successivo e
    # una vista temp droppata romperebbe la definizione (smoke test 2026-11-29)
    idx = original_sql.upper().find(" AS ")
    if idx < 0:
        logger.warning(
            f"Definizione della vista non interpretabile: {original_sql[:80]}..."
        )
        con.close()
        return
    body = original_sql[idx + 4:].rstrip().rstrip(";")

    col_list = ", ".join(f"d.{c}" for c in DVV_VIEW_COLUMNS)
    try:
        # La base viene materializzata in TABELLA prima del LEFT JOIN: il body
        # reale contiene scalar subquery correlate (generate_series con
        # (SELECT min/max ...)) e DuckDB solleva 'Non-inner join on correlated
        # columns not supported' se il join eredita quel contesto da un CTE.
        con.execute(f"CREATE OR REPLACE TABLE ml_features_base_mat AS {body}")
        con.execute(
            f"""
            CREATE OR REPLACE VIEW ml_features_ready_view AS
            SELECT l.* EXCLUDE (_dvv_join_date), {col_list}
            FROM (
                SELECT *, CAST(timestamp AS DATE) - INTERVAL 1 DAY AS _dvv_join_date
                FROM ml_features_base_mat
            ) l
            LEFT JOIN subsurface_dvv_daily d
              ON d.date = l._dvv_join_date;
            """
        )
    except Exception as exc:
        logger.warning(
            f"Estensione vista ML con colonne dv/v non riuscita ({exc}): "
            "la vista resta in forma base (senza feature dv/v). "
            "Il resto della pipeline prosegue."
        )
        con.close()
        return
    con.close()
    logger.info(
        f"ml_features_ready_view estesa con {len(DVV_VIEW_COLUMNS)} colonne dv/v "
        "(LEFT JOIN su date)"
    )


def run(
    db_path: Path,
    waveform_dirs: Sequence[Path | str],
    cache_npz: Path,
    out_csv: Path,
    start: str | None = None,
    end: str | None = None,
    freq_min: float = 0.5,
    freq_max: float = 2.0,
    coda_min: float = 8.0,
    coda_max: float = 20.0,
    baseline_days: int = BASELINE_DAYS,
    rolling_baseline: bool = False,
    update_ml: bool = False,
    cache_surf_npz: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipeline completa: cache CCF incrementale -> dv/v -> report + DB."""
    logger.info(
        f"dv/v: banda {freq_min}-{freq_max} Hz, coda {coda_min}-{coda_max} s, "
        f"baseline {baseline_days} giorni "
        f"({'mobile' if rolling_baseline else 'statico'})"
    )
    days, ccf, pairs, lags = compute_or_update_ccf_cache(
        waveform_dirs,
        fmin=freq_min,
        fmax=freq_max,
        cache_npz=cache_npz,
        start=start,
        end=end,
        pairs=PAIRS,
        chan=CHAN,
        target_fs=TARGET_FS,
        max_lag_sec=MAX_LAG_SEC,
    )
    if len(days) == 0:
        logger.warning("Nessun giorno di CCF valido: pipeline terminata")
        return pd.DataFrame(), pd.DataFrame()

    df_net, df_pairs = compute_network_dvv(
        days, ccf, pairs, lags,
        coda_min=coda_min, coda_max=coda_max,
        baseline_days=baseline_days,
        use_static_baseline=not rolling_baseline,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_net.to_csv(out_csv, index=False)
    df_pairs.to_csv(
        out_csv.parent / (out_csv.stem + "_pairs.csv"), index=False
    )
    logger.info(f"Report salvati in {out_csv.parent} ({len(df_net)} giorni)")

    save_dvv_tables(db_path, df_net, df_pairs)
    if update_ml:
        update_ml_view(db_path)

    # Aggancio dei regimi strutturali (subsurface_regimes_daily): se la
    # cache della banda superficiale 2.0-4.0 Hz esiste, la pipeline aggiorna
    # automaticamente anche la classificazione causale dei 4 regimi.
    if cache_surf_npz is not None and Path(cache_surf_npz).exists():
        from src.interferometry.regimes import run_regimes_from_caches

        df_regimes = run_regimes_from_caches(
            db_path=db_path,
            cache_deep_npz=cache_npz,
            cache_surf_npz=Path(cache_surf_npz),
            coda_min=coda_min,
            coda_max=coda_max,
            baseline_days=baseline_days,
        )
        logger.info(
            f"Regimi strutturali aggiornati: {len(df_regimes)} giorni in "
            f"subsurface_regimes_daily"
        )
    else:
        logger.info(
            "Cache banda superficiale assente (--cache-surf-npz): "
            "subsurface_regimes_daily non aggiornata"
        )
    return df_net, df_pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline dv/v: CCF cache -> dv/v di rete -> DuckDB"
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--waveform-dirs", type=Path, nargs="+", required=True,
                        help="Directory MiniSEED in ordine di priorita'")
    parser.add_argument("--cache-npz", type=Path, default=None,
                        help="Cache CCF (default: runs/real_ingv/ccf_cache/"
                             "ccf_6pairs_{freq}_{freq}Hz.npz)")
    parser.add_argument("--out-csv", type=Path, default=None,
                        help="Report di rete (default: runs/real_ingv/reports/)")
    parser.add_argument("--start", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--freq-min", type=float, default=0.5)
    parser.add_argument("--freq-max", type=float, default=2.0)
    parser.add_argument("--coda-min", type=float, default=8.0)
    parser.add_argument("--coda-max", type=float, default=20.0)
    parser.add_argument("--cache-surf-npz", type=Path,
                        default=Path("runs/real_ingv/ccf_cache/"
                                     "ccf_6pairs_2.0_4.0Hz.npz"),
                        help="Cache CCF banda superficiale 2.0-4.0 Hz: se "
                             "esiste aggiorna anche subsurface_regimes_daily")
    parser.add_argument("--baseline-days", type=int, default=BASELINE_DAYS)
    parser.add_argument("--rolling-baseline", action="store_true",
                        help="Riferimento mobile causale invece che statico")
    parser.add_argument("--update-ml-view", action="store_true",
                        help="Estende ml_features_ready_view con le colonne dv/v")
    args = parser.parse_args()

    cache_npz = args.cache_npz or (
        PROJECT_ROOT / "runs" / "real_ingv" / "ccf_cache"
        / f"ccf_6pairs_{args.freq_min}_{args.freq_max}Hz.npz"
    )
    out_csv = args.out_csv or (
        DEFAULT_REPORTS / f"dvv_network_{args.freq_min}_{args.freq_max}Hz.csv"
    )

    run(
        db_path=args.db_path,
        waveform_dirs=args.waveform_dirs,
        cache_npz=cache_npz,
        out_csv=out_csv,
        start=args.start,
        end=args.end,
        freq_min=args.freq_min,
        freq_max=args.freq_max,
        coda_min=args.coda_min,
        coda_max=args.coda_max,
        baseline_days=args.baseline_days,
        rolling_baseline=args.rolling_baseline,
        update_ml=args.update_ml_view,
        cache_surf_npz=args.cache_surf_npz,
    )


if __name__ == "__main__":
    main()
