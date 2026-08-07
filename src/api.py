"""
FastAPI forecasting service.
POST /forecast — batch inference for a sequence of dates.
GET  /health   — liveness check.
GET  /metrics  — model evaluation metrics.
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, os.path.dirname(__file__))

from data     import generate_demand_data
from features import build_feature_matrix
from model    import DemandForecaster

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("forecasting_api")

app = FastAPI(
    title       = "Demand Forecasting API",
    description = "LightGBM time-series demand forecasting with batch inference",
    version     = "1.0.0",
)

# ── Model state ──────────────────────────────────────────────
_model:    Optional[DemandForecaster] = None
_ref_df:   Optional[pd.DataFrame]    = None
_startup_time = datetime.now(timezone.utc).isoformat()


def get_model() -> DemandForecaster:
    global _model, _ref_df
    if _model is None:
        logger.info("Training model on startup...")
        df      = generate_demand_data(n_days=730)
        _ref_df = df.copy()
        feat_df = build_feature_matrix(df, target_col="demand", date_col="date")
        feat_df = feat_df.dropna()
        feature_cols = [c for c in feat_df.columns
                        if c not in ("date", "demand")]
        X = feat_df[feature_cols]
        y = feat_df["demand"]
        _model = DemandForecaster()
        _model.fit(X, y, n_cv_splits=3)
        logger.info("Model trained. CV MAE=%.2f", _model.metrics.cv_mae_mean)
    return _model


# ── Request / Response schemas ───────────────────────────────

class ForecastRequest(BaseModel):
    dates:          list[str] = Field(..., min_length=1, max_length=365,
                                       description="List of dates (YYYY-MM-DD)")
    include_features: bool    = Field(default=False)

    @field_validator("dates")
    @classmethod
    def validate_dates(cls, v):
        for d in v:
            try:
                datetime.strptime(d, "%Y-%m-%d")
            except ValueError:
                raise ValueError(f"Invalid date format: {d}. Use YYYY-MM-DD")
        return v


class ForecastPoint(BaseModel):
    date:     str
    forecast: float
    lower_ci: Optional[float] = None
    upper_ci: Optional[float] = None


class ForecastResponse(BaseModel):
    forecasts:     list[ForecastPoint]
    model_version: str = "1.0.0"
    generated_at:  str


# ── Endpoints ────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":       "healthy",
        "service":      "demand-forecasting-api",
        "model_loaded": _model is not None,
        "startup_time": _startup_time,
    }


@app.get("/metrics")
def metrics():
    model = get_model()
    return {
        "model_type":    "LightGBM" if True else "GradientBoosting",
        "metrics":       model.metrics.to_dict(),
        "n_features":    len(model.feature_names_),
        "top_features":  dict(list(model.feature_importance().items())[:5]),
    }


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    import time
    t0    = time.perf_counter()
    model = get_model()

    # Build a reference dataframe with history so we can compute lag features
    global _ref_df
    ref   = _ref_df.copy() if _ref_df is not None else generate_demand_data(730)

    new_rows = pd.DataFrame({
        "date":   pd.to_datetime(req.dates),
        "demand": 0.0,
    })
    combined = pd.concat([ref, new_rows], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)

    feat_df  = build_feature_matrix(combined, target_col="demand", date_col="date")
    feat_df  = feat_df.bfill().fillna(0)

    # Filter to requested dates
    mask     = feat_df["date"].astype(str).isin(req.dates)
    X_pred   = feat_df[mask]
    feat_cols = [c for c in X_pred.columns if c not in ("date","demand")]

    if feat_cols != model.feature_names_:
        # Align columns
        for col in model.feature_names_:
            if col not in X_pred.columns:
                X_pred[col] = 0.0
        X_pred = X_pred[model.feature_names_]

    preds    = model.predict(X_pred[model.feature_names_])
    std_est  = float(model.metrics.rmse) if model.metrics else 10.0

    points = []
    for i, date_str in enumerate(req.dates):
        val = float(preds[i]) if i < len(preds) else 0.0
        points.append(ForecastPoint(
            date     = date_str,
            forecast = round(val, 2),
            lower_ci = round(max(0, val - 1.96 * std_est), 2),
            upper_ci = round(val + 1.96 * std_est, 2),
        ))

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("forecast dates=%d latency_ms=%.0f", len(req.dates), elapsed)

    return ForecastResponse(
        forecasts    = points,
        generated_at = datetime.now(timezone.utc).isoformat(),
    )
