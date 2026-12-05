"""Automated unit & integration tests for CGM Glucose Forecasting Flask API."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_metadata_and_stats(client):
    m = client.get("/metadata").get_json()
    assert "metrics_30m" in m
    assert m["metrics_30m"]["Clarke_AB_pct"] > 95.0

    s = client.get("/stats/summary").get_json()
    assert "eda" in s
    assert s["eda"]["n_raw_readings"] > 100000
    assert len(s["sample_patients"]) >= 3


def test_yuwell_3min_sample(client):
    resp = client.get("/samples/yuwell_3min")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "agp" in data
    assert "forecast" in data
    assert 1.8 <= data["forecast"]["pred_30m_mmol"] <= 30.0


def test_analyze_custom_semicolon_yuwell_csv(client):
    ts = pd.date_range("2026-10-01 08:00:00", periods=60, freq="3min")
    vals = [6.2 - 0.03 * i for i in range(60)]
    lines = ["Timestamp;Glucose (mmol/L)"] + [f"{t.strftime('%Y-%m-%d %H:%M:%S')};{v:.1f}" for t, v in zip(ts, vals)]
    resp = client.post("/analyze/csv", json={"csv_text": "\n".join(lines), "source": "test_yuwell"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["agp"]["n_readings"] == 60
    assert "hypo_prob_60m" in data["forecast"]


def test_predict_point_hypo_alert(client):
    resp = client.post("/predict/point", json={
        "glucose_now": 4.0, "lag_15m": 4.8, "lag_30m": 5.6, "lag_45m": 6.2,
        "lag_60m": 6.6, "lag_90m": 7.0, "lag_120m": 7.2, "hour": 2.5,
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["pred_30m_mmol"] < 4.8
    assert data["advice"]["level"] == "hypo_alert"


def test_analyze_csv_validation(client):
    resp = client.post("/analyze/csv", json={})
    assert resp.status_code == 400
