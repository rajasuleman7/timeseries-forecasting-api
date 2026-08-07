"""
LightGBM forecasting model with time-aware cross-validation.
"""
import json
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class ForecastMetrics:
    mae:  float
    rmse: float
    mape: float
    cv_mae_mean: float = 0.0
    cv_mae_std:  float = 0.0

    def to_dict(self) -> dict:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def time_series_cv(X: np.ndarray, y: np.ndarray,
                   n_splits: int = 5,
                   test_size: int = 30) -> list[dict]:
    """
    Time-aware cross-validation (walk-forward / expanding window).
    Each fold trains on all data up to a cutoff and tests on the next test_size rows.
    """
    n         = len(X)
    min_train = n - (n_splits * test_size)
    if min_train < test_size:
        min_train = test_size

    folds = []
    for i in range(n_splits):
        train_end = min_train + i * test_size
        test_end  = train_end + test_size
        if test_end > n:
            break
        folds.append({
            "train": (0, train_end),
            "test":  (train_end, test_end),
        })
    return folds


class DemandForecaster:
    """
    LightGBM (or GBM fallback) demand forecaster.
    Trained with time-aware cross-validation; produces point forecasts.
    """

    def __init__(self, params: Optional[dict] = None):
        self.params = params or {
            "n_estimators":  300,
            "learning_rate": 0.05,
            "max_depth":     6,
            "num_leaves":    63,
            "subsample":     0.8,
            "colsample_bytree": 0.8,
            "reg_alpha":     0.1,
            "reg_lambda":    0.1,
            "random_state":  42,
            "verbose":      -1,
        }
        self.model  = None
        self.metrics: Optional[ForecastMetrics] = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series,
            n_cv_splits: int = 3) -> "DemandForecaster":
        self.feature_names_ = list(X.columns)
        X_np, y_np = X.values, y.values

        # Time-aware CV
        folds    = time_series_cv(X_np, y_np, n_splits=n_cv_splits, test_size=30)
        cv_maes  = []
        for fold in folds:
            tr_s, tr_e = fold["train"]
            te_s, te_e = fold["test"]
            model = self._build_model()
            model.fit(X_np[tr_s:tr_e], y_np[tr_s:tr_e])
            preds = model.predict(X_np[te_s:te_e])
            cv_maes.append(float(mean_absolute_error(y_np[te_s:te_e], preds)))

        # Final fit on all data
        self.model = self._build_model()
        self.model.fit(X_np, y_np)

        preds = self.model.predict(X_np)
        mae   = float(mean_absolute_error(y_np, preds))
        rmse  = float(np.sqrt(mean_squared_error(y_np, preds)))
        mape  = float(np.mean(np.abs((y_np - preds) / (y_np + 1e-8))) * 100)

        self.metrics = ForecastMetrics(
            mae=round(mae, 4), rmse=round(rmse, 4), mape=round(mape, 4),
            cv_mae_mean=round(float(np.mean(cv_maes)), 4),
            cv_mae_std =round(float(np.std(cv_maes)),  4),
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict()")
        return np.maximum(0, self.model.predict(X.values))

    def _build_model(self):
        if HAS_LGB:
            p = {k: v for k, v in self.params.items()
                 if k not in ("verbose",)}
            return lgb.LGBMRegressor(**p, verbose=-1)
        # Fallback: sklearn GBM (compatible API)
        sklearn_keys = {"n_estimators","learning_rate","max_depth","subsample","random_state"}
        p = {k: v for k, v in self.params.items() if k in sklearn_keys}
        return GradientBoostingRegressor(**p)

    def feature_importance(self) -> dict:
        if self.model is None:
            return {}
        try:
            imp = self.model.feature_importances_
            return dict(sorted(
                zip(self.feature_names_, imp.tolist()),
                key=lambda x: x[1], reverse=True,
            ))
        except AttributeError:
            return {}
