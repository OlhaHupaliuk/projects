"""Тести API і ознак. Redis і MongoDB не потрібні: сервіс має працювати і без них."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

os.environ.pop("REDIS_URL", None)
os.environ.pop("MONGO_URL", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "api"))

import app as service  # noqa: E402
from ml.features import FEATURES, LEAKAGE_FIELDS, distance_center_km, model_frame  # noqa: E402

LISTING = {"accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0, "room_type": "Ціле житло",
           "neighbourhood": "Arroios", "property_type": "Entire rental unit", "checkin_month": 10}


@pytest.fixture
def client():
    return service.app.test_client()


def post(client, payload):
    return client.post("/predict/price", json=payload)


def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["redis"] is False and body["mongo"] is False


def test_metadata_lists_choices(client):
    body = client.get("/metadata").get_json()
    assert "Arroios" in body["neighbourhoods"] and "Ціле житло" in body["room_types"]


def test_prediction_is_plausible_and_range_contains_it(client):
    body = post(client, LISTING).get_json()
    assert 20 <= body["predicted_price_eur"] <= 1000
    assert body["price_range_eur"]["min"] <= body["predicted_price_eur"] <= body["price_range_eur"]["max"]
    assert body["currency"] == "EUR" and body["municipality"] == "Lisboa"


def test_prediction_works_without_optional_fields(client):
    required = {k: LISTING[k] for k in ("accommodates", "bedrooms", "beds", "bathrooms", "room_type", "neighbourhood")}
    assert post(client, required).status_code == 200


def test_bigger_home_costs_more(client):
    small = post(client, {**LISTING, "accommodates": 2, "bedrooms": 1, "beds": 1}).get_json()["predicted_price_eur"]
    big = post(client, {**LISTING, "accommodates": 8, "bedrooms": 4, "beds": 5, "bathrooms": 3.0}).get_json()["predicted_price_eur"]
    assert big > small


def test_private_room_is_cheaper_than_entire_home(client):
    home = post(client, LISTING).get_json()["predicted_price_eur"]
    room = post(client, {**LISTING, "room_type": "Приватна кімната", "property_type": "Private room in rental unit",
                         "accommodates": 2, "bedrooms": 1, "beds": 1}).get_json()["predicted_price_eur"]
    assert room < home


def test_asking_price_verdict(client):
    assert post(client, {**LISTING, "asking_price_eur": 5000}).get_json()["asking_verdict"] == "завищена"
    assert post(client, {**LISTING, "asking_price_eur": 1}).get_json()["asking_verdict"] == "занижена"


@pytest.mark.parametrize("change", [{"accommodates": 99}, {"accommodates": "4"}, {"accommodates": True},
                                    {"neighbourhood": "Київ"}, {"room_type": "Замок"}, {"checkin_month": 13},
                                    {"has_pool": 5}, {"asking_price_eur": -3}])
def test_bad_input_returns_400(client, change):
    response = post(client, {**LISTING, **change})
    assert response.status_code == 400 and "error" in response.get_json()


def test_missing_required_field_returns_400(client):
    assert post(client, {k: v for k, v in LISTING.items() if k != "bathrooms"}).status_code == 400


def test_non_json_returns_400(client):
    assert client.post("/predict/price", data="abc").status_code == 400


def test_unknown_route_returns_json(client):
    response = client.get("/nope")
    assert response.status_code == 404 and "error" in response.get_json()


def test_features_do_not_contain_price_fields():
    assert not set(FEATURES) & LEAKAGE_FIELDS
    frame = model_frame(pd.DataFrame([{**LISTING, "price_eur": 100, "estimated_revenue_l365d": 9999}]))
    assert list(frame.columns) == FEATURES


def test_derived_features():
    frame = model_frame(pd.DataFrame([{**LISTING, "latitude": 38.7075, "longitude": -9.1364}]))
    assert frame.loc[0, "beds_per_guest"] == 0.5 and frame.loc[0, "baths_per_guest"] == 0.25
    assert frame.loc[0, "distance_center_km"] == 0


def test_distance_is_realistic():
    # Від центру Лісабона до Сінтри близько 25 км.
    assert 20 < distance_center_km(38.7990, -9.3880) < 30
