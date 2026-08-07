"""Tests for time-series feature engineering."""
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import (make_lag_features, make_rolling_features,
                      make_calendar_features, build_feature_matrix)


def make_df(n=60):
    dates  = pd.date_range("2023-01-01", periods=n, freq="D")
    demand = np.random.default_rng(0).normal(100, 10, n)
    return pd.DataFrame({"date": dates, "demand": demand})


def test_lag_features_created():
    df  = make_df()
    out = make_lag_features(df, "demand", [1, 7])
    assert "demand_lag_1" in out.columns
    assert "demand_lag_7" in out.columns


def test_lag_introduces_nulls():
    df  = make_df()
    out = make_lag_features(df, "demand", [7])
    assert out["demand_lag_7"].isna().sum() == 7


def test_rolling_features_created():
    df  = make_df()
    out = make_rolling_features(df, "demand", [7])
    assert "demand_roll_mean_7" in out.columns
    assert "demand_roll_std_7"  in out.columns


def test_calendar_features_created():
    df  = make_df()
    out = make_calendar_features(df, "date")
    for col in ("day_of_week","month","is_weekend","sin_week","cos_year"):
        assert col in out.columns


def test_build_feature_matrix_returns_more_cols():
    df  = make_df()
    out = build_feature_matrix(df, "demand", "date")
    assert out.shape[1] > df.shape[1]


def test_is_weekend_binary():
    df  = make_df()
    out = make_calendar_features(df, "date")
    assert set(out["is_weekend"].unique()).issubset({0, 1})
