"""Test unitari per src/interferometry/regimes.py (causalita', regimi e DuckDB)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.interferometry.regimes import (
    REGIME_LABELS,
    classify_structural_regimes,
    compute_rheological_index,
    compute_spatial_convergence,
    compute_vertical_coupling,
    evaluate_regime_synoptic_risk,
    save_regimes_table,
)


def _make_synthetic_inputs(n_days: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)

    # Segnale comune + perturbazioni per coppia
    common_deep = 0.25 * np.sin(2.0 * np.pi * t / 18.0)
    common_surf = 0.25 * np.sin(2.0 * np.pi * t / 18.0 + 0.15)

    pairs = ["CAAM-CBAG", "CAAM-CAWE", "CAAM-CNIS", "CAAM-CBAC", "CAWE-CBAG", "CPIS-CBAG"]
    pair_rows = []
    for idx, p in enumerate(pairs):
        series_p = common_deep + rng.normal(0.0, 0.06, size=n_days) + 0.03 * (idx - 2.5)
        for d, val in zip(dates, series_p):
            pair_rows.append({"date": d, "pair": p, "dv_v": float(val), "cc": 0.85})
    df_pairs = pd.DataFrame(pair_rows)

    df_net_deep = pd.DataFrame(
        {
            "date": dates,
            "dv_v_med": common_deep + rng.normal(0.0, 0.02, size=n_days),
            "dv_v_zscore": (common_deep - common_deep.mean()) / common_deep.std(),
        }
    )
    df_net_surf = pd.DataFrame(
        {
            "date": dates,
            "dv_v_med": common_surf + rng.normal(0.0, 0.02, size=n_days),
        }
    )
    df_decorr = pd.DataFrame(
        {
            "date": dates,
            "decorr_deep_zscore": rng.normal(0.2, 0.8, size=n_days),
        }
    )
    return dates, df_net_deep, df_pairs, df_net_surf, df_decorr


def test_strict_causality_no_future_leakage() -> None:
    """Modificare i dati per t > t0 non deve alterare alcun output per t <= t0."""
    dates, df_net_deep, df_pairs, df_net_surf, df_decorr = _make_synthetic_inputs(n_days=75)
    t0 = pd.Timestamp("2025-02-15")  # giorno 45

    res_orig = classify_structural_regimes(df_net_deep, df_pairs, df_net_surf, df_decorr)

    # Perturbazione drastica sul futuro (t > t0)
    df_net_deep_mod = df_net_deep.copy()
    df_net_surf_mod = df_net_surf.copy()
    df_pairs_mod = df_pairs.copy()
    df_decorr_mod = df_decorr.copy()

    df_net_deep_mod.loc[df_net_deep_mod["date"] > t0, "dv_v_med"] *= -15.0
    df_net_deep_mod.loc[df_net_deep_mod["date"] > t0, "dv_v_zscore"] += 9.5
    df_net_surf_mod.loc[df_net_surf_mod["date"] > t0, "dv_v_med"] += 8.0
    df_pairs_mod.loc[df_pairs_mod["date"] > t0, "dv_v"] *= -20.0
    df_decorr_mod.loc[df_decorr_mod["date"] > t0, "decorr_deep_zscore"] += 12.0

    res_mod = classify_structural_regimes(
        df_net_deep_mod, df_pairs_mod, df_net_surf_mod, df_decorr_mod
    )

    past_orig = res_orig[res_orig["date"] <= t0].reset_index(drop=True)
    past_mod = res_mod[res_mod["date"] <= t0].reset_index(drop=True)

    pd.testing.assert_frame_equal(past_orig, past_mod, check_exact=False, rtol=1e-12, atol=1e-12)


def test_four_regimes_classification_and_warmup() -> None:
    """Verifica che tutti e 4 i regimi (1..4) e il warmup (0) vengano assegnati correttamente."""
    n_days = 100
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)

    # Costruisce 4 blocchi distinti dopo la baseline iniziale
    base_wave = np.sin(2.0 * np.pi * t / 10.0)
    anti_wave = -base_wave

    deep_med = base_wave.copy()
    surf_med = base_wave.copy()

    # Giorni 45..64: forte correlazione verticale e spaziale -> Regime 1 (Convergenza Globale)
    # Giorni 65..82: bassa correlazione verticale (surf opposto a deep), alta spaziale -> Regime 3
    surf_med[65:83] = anti_wave[65:83]

    # Giorni 83..99: bassa correlazione verticale E bassa correlazione spaziale -> Regime 4
    surf_med[83:] = anti_wave[83:]

    pairs = ["CAAM-CBAG", "CAAM-CAWE", "CAAM-CNIS", "CAAM-CBAC", "CAWE-CBAG", "CPIS-CBAG"]
    rows = []
    for idx, p in enumerate(pairs):
        s_p = base_wave.copy()
        # Nel blocco finale (83..99) le tratte sono ortogonali / sfasate tra loro
        s_p[83:] = np.sin(2.0 * np.pi * t[83:] / 10.0 + idx * np.pi / 3.0)
        for d, val in zip(dates, s_p):
            rows.append({"date": d, "pair": p, "dv_v": float(val)})
    df_pairs = pd.DataFrame(rows)

    df_net_deep = pd.DataFrame({"date": dates, "dv_v_med": deep_med, "dv_v_zscore": deep_med})
    df_net_surf = pd.DataFrame({"date": dates, "dv_v_med": surf_med})

    out = classify_structural_regimes(df_net_deep, df_pairs, df_net_surf)

    # I primi giorni di warmup devono avere regime_id == 0
    assert (out.iloc[:15]["regime_id"] == 0).all()
    assert set(out["regime_label"]).issubset(set(REGIME_LABELS.values()))

    # Verifica presenza dei regimi chiave nelle rispettive finestre
    assert 1 in set(out.iloc[45:62]["regime_id"])
    assert 3 in set(out.iloc[72:82]["regime_id"])
    assert 4 in set(out.iloc[90:99]["regime_id"])


def test_gap_reindexing_prevents_window_compression() -> None:
    """Un buco di 20 giorni non deve comprimere le finestre mobili di 14 giorni."""
    dates_a = pd.date_range("2025-01-01", periods=20, freq="D")
    dates_b = pd.date_range("2025-02-10", periods=10, freq="D")  # gap di 20 giorni
    dates = dates_a.append(dates_b)

    df_deep = pd.DataFrame({"date": dates, "dv_v_med": np.linspace(-0.2, 0.2, len(dates))})
    df_surf = pd.DataFrame({"date": dates, "dv_v_med": np.linspace(-0.1, 0.3, len(dates))})

    vc = compute_vertical_coupling(df_deep, df_surf, conv_window_days=14, conv_min_obs=7)
    # Calendario continuo: 50 giorni (01 Jan -> 19 Feb)
    assert len(vc) == 50
    # Nei primi 6 giorni dopo il buco (10..15 Feb), i giorni validi nella finestra
    # solare di 14 giorni sono <= 6 (< min_obs=7), quindi vert_conv_14d deve essere NaN!
    assert vc.loc["2025-02-10":"2025-02-15", "vert_conv_14d"].isna().all()
    assert np.isfinite(vc.loc["2025-02-16", "vert_conv_14d"])


def test_rheological_index_and_duckdb_upsert(tmp_path: Path) -> None:
    """Verifica calcolo indice reologico, rischio sinottico e upsert DuckDB."""
    dates, df_net_deep, df_pairs, df_net_surf, df_decorr = _make_synthetic_inputs(n_days=60)
    regimes_df = classify_structural_regimes(df_net_deep, df_pairs, df_net_surf, df_decorr)

    rheol = compute_rheological_index(df_net_deep, df_decorr)
    assert len(rheol) == 60
    assert rheol.notna().all()

    risk_tbl = evaluate_regime_synoptic_risk(regimes_df, event_dates=[pd.Timestamp("2025-02-20")], horizon_days=7)
    assert len(risk_tbl) == 4
    assert list(risk_tbl["regime_id"]) == [1, 2, 3, 4]

    db_file = tmp_path / "test_regimes.duckdb"
    save_regimes_table(db_file, regimes_df)
    # Secondo salvataggio: deve essere idempotente (nessun duplicato)
    save_regimes_table(db_file, regimes_df)

    con = duckdb.connect(str(db_file), read_only=True)
    n_rows = con.execute("SELECT COUNT(*) FROM subsurface_regimes_daily").fetchone()[0]
    con.close()
    assert n_rows == 60
