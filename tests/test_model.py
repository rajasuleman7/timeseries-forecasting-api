"""Tests for forecasting model."""
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import DemandForecaster, time_series_cv, ForecastMetrics
from data  import generate_demand_data
from features import build_feature_matrix


def get_Xy(n=300):
    df       = generate_demand_data(n_days=n)
    feat_df  = build_feature_matrix(df, "demand", "date").dropna()
    feat_cols= [c for c in feat_df.columns if c not in ("date","demand")]
    return feat_df[feat_cols], feat_df["demand"]


def test_fit_returns_self():
    X, y = get_Xy()
    m    = DemandForecaster()
    assert m.fit(X, y, n_cv_splits=2) is m


def test_predict_shape():
    X, y = get_Xy()
    m    = DemandForecaster()
    m.fit(X, y, n_cv_splits=2)
    preds = m.predict(X)
    assert preds.shape == (len(X),)


def test_predict_nonnegative():
    X, y = get_Xy()
    m    = DemandForecaster()
    m.fit(X, y, n_cv_splits=2)
    assert (m.predict(X) >= 0).all()


def test_metrics_set_after_fit():
    X, y = get_Xy()
    m    = DemandForecaster()
    m.fit(X, y, n_cv_splits=2)
    assert m.metrics is not None
    assert m.metrics.mae > 0
    assert m.metrics.rmse >= m.metrics.mae


def test_feature_importance_nonempty():
    X, y = get_Xy()
    m    = DemandForecaster()
    m.fit(X, y, n_cv_splits=2)
    imp = m.feature_importance()
    assert len(imp) > 0


def test_time_series_cv_non_overlapping():
    X  = np.zeros((200, 3))
    y  = np.zeros(200)
    folds = time_series_cv(X, y, n_splits=3, test_size=30)
    for f in folds:
        tr_e = f["train"][1]
        te_s = f["test"][0]
        assert tr_e == te_s   # no gap between train end and test start
