"""Smoke tests for pipeline modules."""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.build_features import add_temporal_features, add_lag_features
from src.evaluation.metrics import regression_metrics


def test_temporal_features():
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=5, freq="h")})
    out = add_temporal_features(df.copy())
    assert "hour" in out.columns
    assert "is_weekend" in out.columns


def test_lag_features():
    df = pd.DataFrame({"aqi": [10, 20, 30, 40, 50]})
    out = add_lag_features(df.copy(), lags=(1, 2))
    assert "aqi_lag_1" in out.columns
    assert out["aqi_lag_1"].iloc[1] == 10


def test_metrics():
    m = regression_metrics([1, 2, 3], [1, 2, 3])
    assert m["rmse"] == 0.0
    assert m["r2"] == 1.0