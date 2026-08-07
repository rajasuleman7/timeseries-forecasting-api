"""
Time-series feature engineering.
Builds lag features, rolling statistics, calendar features, and target encoding.
"""
import numpy as np
import pandas as pd
from typing import Optional


def make_lag_features(df: pd.DataFrame, target_col: str,
                      lags: list[int]) -> pd.DataFrame:
    """Add lag features: target shifted by each lag value."""
    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df


def make_rolling_features(df: pd.DataFrame, target_col: str,
                           windows: list[int]) -> pd.DataFrame:
    """Add rolling mean and std for each window size."""
    df = df.copy()
    for w in windows:
        df[f"{target_col}_roll_mean_{w}"] = (
            df[target_col].shift(1).rolling(w).mean()
        )
        df[f"{target_col}_roll_std_{w}"] = (
            df[target_col].shift(1).rolling(w).std()
        )
    return df


def make_calendar_features(df: pd.DataFrame,
                            date_col: str = "date") -> pd.DataFrame:
    """Extract calendar features from a date column."""
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["day_of_week"]   = dt.dt.dayofweek
    df["day_of_month"]  = dt.dt.day
    df["week_of_year"]  = dt.dt.isocalendar().week.astype(int)
    df["month"]         = dt.dt.month
    df["quarter"]       = dt.dt.quarter
    df["is_weekend"]    = (dt.dt.dayofweek >= 5).astype(int)
    df["day_of_year"]   = dt.dt.dayofyear
    # Fourier terms for weekly seasonality
    df["sin_week"] = np.sin(2 * np.pi * df["day_of_year"] / 7)
    df["cos_week"] = np.cos(2 * np.pi * df["day_of_year"] / 7)
    # Fourier terms for annual seasonality
    df["sin_year"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["cos_year"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df


def build_feature_matrix(df: pd.DataFrame,
                          target_col: str,
                          date_col: str = "date",
                          lags: Optional[list] = None,
                          windows: Optional[list] = None) -> pd.DataFrame:
    """Full feature pipeline in one call."""
    lags    = lags    or [1, 7, 14, 28]
    windows = windows or [7, 14, 28]
    df = make_lag_features(df, target_col, lags)
    df = make_rolling_features(df, target_col, windows)
    if date_col in df.columns:
        df = make_calendar_features(df, date_col)
    return df
