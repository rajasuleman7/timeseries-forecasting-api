"""Tests for FastAPI endpoints."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fastapi.testclient import TestClient
import api as api_module
# Reset model state for each test run
api_module._model   = None
api_module._ref_df  = None
from api import app

client = TestClient(app)


def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_forecast_valid_request():
    r = client.post("/forecast", json={"dates": ["2023-06-01","2023-06-02"]})
    assert r.status_code == 200
    data = r.json()
    assert "forecasts" in data
    assert len(data["forecasts"]) == 2


def test_forecast_values_nonnegative():
    r = client.post("/forecast", json={"dates": ["2023-07-04"]})
    assert r.status_code == 200
    for pt in r.json()["forecasts"]:
        assert pt["forecast"] >= 0


def test_forecast_invalid_date_format():
    r = client.post("/forecast", json={"dates": ["not-a-date"]})
    assert r.status_code == 422


def test_metrics_endpoint():
    # Ensure model is loaded
    client.post("/forecast", json={"dates": ["2023-01-01"]})
    r = client.get("/metrics")
    assert r.status_code == 200
    for key in ("mae","rmse","mape"):
        assert key in r.json()["metrics"]
