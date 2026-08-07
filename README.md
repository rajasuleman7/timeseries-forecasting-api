# Time-Series Demand Forecasting API

A **LightGBM** demand forecasting service with time-aware cross-validation, lag/rolling/calendar feature engineering, and a **FastAPI** endpoint for batch inference with confidence intervals.

---

## Features

- **LightGBM regressor** — gradient boosting optimised for time-series regression; falls back to sklearn `GradientBoostingRegressor` if LightGBM is unavailable
- **Time-aware cross-validation** — walk-forward / expanding-window CV; never leaks future data into training folds
- **Lag features** — target shifted by 1, 7, 14, 28 days
- **Rolling statistics** — rolling mean and std for windows of 7, 14, 28 days
- **Calendar features** — day of week, month, quarter, weekend flag, Fourier terms for weekly and annual seasonality
- **Batch inference API** — `POST /forecast` accepts a list of dates and returns forecast + 95% confidence interval per date
- **`/metrics` endpoint** — exposes CV MAE, RMSE, MAPE, and top feature importances
- **`/health` endpoint** — liveness check with model-loaded status
- **17 unit tests** — features, model CV correctness, API endpoints, date validation

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Model | LightGBM 4.3+ (sklearn GBM fallback) |
| API Framework | FastAPI + Uvicorn |
| Validation | Pydantic v2 |
| Feature Engineering | pandas, numpy |
| Testing | pytest + FastAPI TestClient |

---

## Project Structure

```
timeseries-forecasting-api/
├── src/
│   ├── data.py       # Synthetic demand data generator (trend + seasonality + noise)
│   ├── features.py   # Lag, rolling, calendar, and Fourier feature builders
│   ├── model.py      # DemandForecaster with time-aware CV and feature importance
│   └── api.py        # FastAPI app — /health, /metrics, /forecast
├── tests/
│   ├── test_features.py  # 6 feature engineering tests
│   ├── test_model.py     # 6 model tests (CV, metrics, non-negative output)
│   └── test_api.py       # 5 API endpoint tests
└── run.py            # Uvicorn entry point
```

---

## Setup

```bash
git clone https://github.com/rajasuleman7/timeseries-forecasting-api.git
cd timeseries-forecasting-api
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

---

## Running the API

```bash
python run.py
```

API starts at **http://localhost:8000**. Interactive docs at **http://localhost:8000/docs**.

---

## API Endpoints

### `POST /forecast`

Batch inference for one or more dates.

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"dates": ["2024-01-01", "2024-01-02", "2024-01-07"]}'
```

Response:
```json
{
  "forecasts": [
    {"date": "2024-01-01", "forecast": 118.42, "lower_ci": 99.84, "upper_ci": 137.00},
    {"date": "2024-01-02", "forecast": 112.87, "lower_ci": 94.29, "upper_ci": 131.45},
    {"date": "2024-01-07", "forecast": 121.33, "lower_ci": 102.75, "upper_ci": 139.91}
  ],
  "model_version": "1.0.0",
  "generated_at": "2024-11-15T10:30:00Z"
}
```

### `GET /metrics`

```json
{
  "model_type": "LightGBM",
  "metrics": {"mae": 7.23, "rmse": 9.41, "mape": 6.87, "cv_mae_mean": 8.12, "cv_mae_std": 1.23},
  "n_features": 18,
  "top_features": {"demand_lag_1": 0.31, "demand_roll_mean_7": 0.18, ...}
}
```

### `GET /health`

```json
{"status": "healthy", "service": "demand-forecasting-api", "model_loaded": true}
```

---

## Time-Aware Cross-Validation

Standard k-fold CV shuffles data randomly — this leaks future information into training. This project uses **walk-forward (expanding window) CV**:

```
Fold 1: Train [0..N]     → Test [N..N+30]
Fold 2: Train [0..N+30]  → Test [N+30..N+60]
Fold 3: Train [0..N+60]  → Test [N+60..N+90]
```

Each test window only sees data that would have been available at that point in time.

---

## Tests

```bash
pytest tests/ -v
# 17 tests: features, model, API
```

---

## Key Technical Decisions

**Why LightGBM over Prophet?**
LightGBM allows arbitrary feature engineering (lag features, external regressors, interaction terms) and is significantly faster to train and tune. Prophet is easier to interpret but less flexible for adding custom features.

**Why lag features instead of a recurrent model?**
Tree-based models can't process sequential inputs natively, but they excel at tabular data. By converting time-series structure into lag and rolling features, LightGBM learns temporal patterns without sequential processing — and often matches LSTM accuracy on structured tabular forecasting tasks.

**Why confidence intervals via RMSE?**
A rigorous approach would use quantile regression (LightGBM supports this via `objective="quantile"`). Here, symmetric ±1.96σ intervals based on in-sample RMSE give a fast approximation suitable for a portfolio demonstration. Quantile regression would be the production upgrade.
