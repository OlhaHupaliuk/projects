"""
Unit and Integration Tests for Telco Churn API.
Course: Data Analysis Systems Design (Pavlyshenko B.M.)
Student: Hupaliuk Olha, FeI-46
"""

import os
import sys
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from api.app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_health_endpoint(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'healthy'
    assert data['model_loaded'] is True

def test_metadata_endpoint(client):
    response = client.get('/metadata')
    assert response.status_code == 200
    data = response.get_json()
    assert 'optimal_threshold' in data
    assert 'allowed_values' in data

def test_stats_summary_endpoint(client):
    response = client.get('/stats/summary')
    assert response.status_code == 200
    data = response.get_json()
    assert 'eda_summary' in data
    assert 'model_metrics' in data

def test_predict_churn_single(client):
    sample = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85
    }
    response = client.post('/predict/churn', json=sample)
    assert response.status_code == 200
    data = response.get_json()
    assert 'churn_probability' in data
    assert 'churn_prediction' in data
    assert 'risk_level' in data
    assert 'retention_recommendations' in data
    assert isinstance(data['retention_recommendations'], list)

def test_predict_churn_high_risk_recommendations(client):
    high_risk_customer = {
        "gender": "Male",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0
    }
    response = client.post('/predict/churn', json=high_risk_customer)
    assert response.status_code == 200
    data = response.get_json()
    assert data['churn_probability'] > 0.4
    assert len(data['retention_recommendations']) > 0

def test_predict_batch(client):
    batch = [
        {
            "customerID": "0001-TEST",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 60,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 65.0,
            "TotalCharges": 3900.0
        }
    ]
    response = client.post('/predict/batch', json=batch)
    assert response.status_code == 200
    data = response.get_json()
    assert data['total_processed'] == 1
    assert len(data['predictions']) == 1

def test_monitoring_recent(client):
    response = client.get('/monitoring/recent')
    assert response.status_code == 200
    data = response.get_json()
    assert 'recent_predictions' in data
