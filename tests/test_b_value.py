"""
Test del calcolo b-value Gutenberg-Richter (examples/mobile_devices).

Verifica che il b-value sia calcolato dalle MAGNITUDINI REALI del catalogo
(catalog_events in DuckDB, o CSV di fallback) e non piu' dal proxy degenere
delta_seconds, e che il PNG Gutenberg-Richter venga effettivamente scritto.

Metodo di verifica: catalogo sintetico estratto da una Gutenberg-Richter con
b noto -> lo stimatore AML deve recuperarlo.
"""

import importlib.util
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PROJECT_ROOT / "examples" / "mobile_devices" / "calculate_b_value.py"

_spec = importlib.util.spec_from_file_location("calculate_b_value", SCRIPT_PATH)
cbv = importlib.util.module_from_spec(_spec)
sys.modules["calculate_b_value"] = cbv
_spec.loader.exec_module(cbv)


def _synthetic_catalog(b_true: float = 1.2, n: int = 2000, mc: float = 1.0,
                        seed: int = 42) -> pd.DataFrame:
    """Catalogo G-R sintetico con b noto (distribuzione 10^(-b*M))."""
    rng = np.random.default_rng(seed)
    # Inversione della CDF: M = mc - log10(U) / b
    u = rng.uniform(10.0 ** (-b_true * 3.0), 1.0, n)  # troncato a mc+3
    mags = mc - np.log10(u) / b_true
    mags = np.clip(mags, mc, mc + 3.0)
    times = pd.date_range("2026-06-01", periods=n, freq="h")
    return pd.DataFrame(
        {"time": times, "magnitude": mags,
         "latitude": 40.82, "longitude": 14.14}
    )


def _make_db(tmp_path: Path, df: pd.DataFrame) -> Path:
    db = tmp_path / "test.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        """
        CREATE TABLE catalog_events (
            event_id VARCHAR PRIMARY KEY, time TIMESTAMP,
            latitude DOUBLE, longitude DOUBLE, depth_km DOUBLE,
            mag_type VARCHAR, magnitude DOUBLE,
            event_location_name VARCHAR, event_type VARCHAR
        );
        """
    )
    con.register("df_ev", df.assign(event_id=[f"E{i}" for i in range(len(df))]))
    con.execute(
        "INSERT INTO catalog_events SELECT event_id, time, latitude, "
        "longitude, 2.0, 'ML', magnitude, 'CF', 'earthquake' FROM df_ev"
    )
    con.unregister("df_ev")
    con.close()
    return db


class TestBValueAml:
    def test_recupera_b_noto(self):
        """Catalogo sintetico con b = 1.2: AML lo recupera entro 0.05."""
        cat = _synthetic_catalog(b_true=1.2)
        b = cbv.b_value_aml(cat["magnitude"].to_numpy(), mc=1.0)
        assert b is not None
        assert b == pytest.approx(1.2, abs=0.05)

    def test_pochi_eventi_sotto_soglia_none(self):
        assert cbv.b_value_aml(np.array([1.1, 1.2, 1.3]), mc=1.0) is None


class TestLeastSquares:
    def test_fit_confronto_con_aml(self):
        cat = _synthetic_catalog(b_true=1.0, seed=7)
        b_ls, intercept, centers, cum = cbv.b_value_least_squares(
            cat["magnitude"].to_numpy(), 1.0, 4.0
        )
        assert b_ls is not None and intercept is not None
        # LS binnato e' notevolmente piu' distorto dell'AML (binning + coda):
        # tolleranza larga, serve solo a confermare l'ordine di grandezza.
        # L'AML sullo stesso catalogo recupera 1.0 con abs=0.05.
        assert b_ls == pytest.approx(1.0, abs=0.25)
        assert centers.size == 20


class TestRollingCausale:
    def test_finestra_chiusa_a_destra(self):
        """Il b-value rolling di un evento NON vede l'evento stesso ne' i futuri.

        Con un solo evento, la finestra e' vuota -> NaN; dal decimo evento in
        poi la finestra conta solo i PRECEDENTI.
        """
        cat = _synthetic_catalog(b_true=1.0, n=60, seed=3)
        rolling = cbv.rolling_b_value(cat, window_days=7, mc=1.0)
        assert math.isnan(rolling["b_rolling"].iloc[0])
        assert rolling["n_events"].iloc[0] == 0
        # n_events cresce con l'arrivo di eventi precedenti
        assert rolling["n_events"].iloc[-1] >= rolling["n_events"].iloc[5]
        # Anti-leakage: aggiungere eventi FUTURI non cambia le stime passate
        future = cat.iloc[:20].assign(
            time=cat["time"].iloc[-1]
            + pd.to_timedelta(np.arange(1, 21), unit="h")
        )
        cat2 = pd.concat([cat, future]).reset_index(drop=True)
        rolling2 = cbv.rolling_b_value(cat2.sort_values("time").reset_index(drop=True),
                                      window_days=7, mc=1.0)
        common = len(rolling)
        assert np.allclose(
            rolling["b_rolling"].to_numpy(),
            rolling2["b_rolling"].iloc[:common].to_numpy(),
            equal_nan=True,
        )


class TestEndToEnd:
    def test_db_reale_e_png_scritto(self, tmp_path, capsys):
        """Dal DuckDB sintetico: report con b corretto E PNG esistente."""
        cat = _synthetic_catalog(b_true=1.2)
        db = _make_db(tmp_path, cat)
        report = tmp_path / "b_value_report.txt"
        png = tmp_path / "b_value.png"

        mags = cbv.load_magnitudes(db, None, "magnitude")
        assert len(mags) == len(cat)
        b_aml = cbv.b_value_aml(mags.to_numpy(), 1.0)
        assert b_aml == pytest.approx(1.2, abs=0.05)

        events = pd.DataFrame(
            {"time": cat["time"], "magnitude": cat["magnitude"]}
        )
        rolling = cbv.rolling_b_value(events, 7, 1.0)
        b_ls, intercept, centers, cum = cbv.b_value_least_squares(
            mags.to_numpy(), 1.0, 4.0
        )
        cbv.make_plot(mags.to_numpy(), b_ls, intercept, centers, cum,
                      1.0, b_aml, rolling, 7, png)
        assert png.exists() and png.stat().st_size > 10_000

    def test_fallback_csv(self, tmp_path):
        """Senza DB: CSV con colonna magnitude (non piu' il proxy delta_seconds)."""
        cat = _synthetic_catalog(b_true=1.0, seed=5)
        csv = tmp_path / "catalog.csv"
        cat[["magnitude"]].to_csv(csv, index=False)
        mags = cbv.load_magnitudes(None, csv, "magnitude")
        assert len(mags) == len(cat)
        assert cbv.b_value_aml(mags.to_numpy(), 1.0) == pytest.approx(1.0, abs=0.05)
