"""
Synthetic demand data generator and loader.
"""
import numpy as np
import pandas as pd


def generate_demand_data(n_days: int = 730, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic daily demand with:
    - Weekly seasonality (weekend dip)
    - Annual seasonality (summer peak)
    - Trend component
    - Holiday spikes
    - Random noise
    """
    rng   = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")

    t     = np.arange(n_days)
    trend = 100 + 0.05 * t

    # Weekly seasonality
    weekly = 20 * np.sin(2 * np.pi * t / 7) +              10 * np.cos(2 * np.pi * t / 7)

    # Annual seasonality
    annual = 30 * np.sin(2 * np.pi * t / 365.25 - np.pi / 2)

    # Noise
    noise  = rng.normal(0, 8, n_days)

    demand = np.maximum(0, trend + weekly + annual + noise).round(2)

    df = pd.DataFrame({"date": dates, "demand": demand})

    # Add external features
    df["day_of_week"]  = df["date"].dt.dayofweek
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["month"]        = df["date"].dt.month
    df["is_holiday"]   = 0

    # Mark some holidays
    holidays = pd.to_datetime(["2022-12-25","2023-12-25","2022-01-01","2023-01-01"])
    df.loc[df["date"].isin(holidays), "is_holiday"] = 1
    df.loc[df["date"].isin(holidays), "demand"]    *= 1.5

    return df
