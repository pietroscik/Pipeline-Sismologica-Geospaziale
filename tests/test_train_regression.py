"""Test: train_risk_model.py supporta task=regression con metriche MAE/RMSE/R2."""
import numpy as np
import pandas as pd

from scripts.train_risk_model import _regression_metrics


def test_regression_metrics_keys():
    y = pd.Series([0, 1, 2, 5, 0])
    p = np.array([0.1, 0.9, 2.1, 4.0, 0.0])
    m = _regression_metrics(y, p)
    assert {"test_mae", "test_rmse", "test_r2", "test_poisson_deviance"} <= set(m)
    assert m["test_mae"] >= 0 and m["test_rmse"] >= m["test_mae"] - 1e-9


def test_regression_metrics_perfect_pred():
    y = pd.Series([1.0, 2.0, 3.0])
    m = _regression_metrics(y, y.to_numpy())
    assert abs(m["test_mae"]) < 1e-9
    assert abs(m["test_r2"] - 1.0) < 1e-9
