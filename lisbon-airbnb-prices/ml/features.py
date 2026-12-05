"""Інженерія ознак: один і той самий код працює під час навчання і в API."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

CENTER = (38.7075, -9.1364)  # Праса-ду-Комерсіу

NUMERIC = [
    "accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights", "latitude", "longitude",
    "distance_center_km", "host_years", "host_listings", "number_of_reviews", "review_scores_rating",
    "review_scores_location", "review_scores_cleanliness", "amenities_count", "checkin_month", "quote_nights",
    "beds_per_guest", "bedrooms_per_guest", "baths_per_guest",
]
AMENITY_FLAGS = [
    "has_ac", "has_pool", "has_dishwasher", "has_washer", "has_elevator", "has_parking", "has_balcony",
    "has_workspace", "has_hot_tub", "has_gym", "has_sea_view", "has_river_view", "is_waterfront",
]
BINARY = ["is_superhost", "shared_bath", "has_license", *AMENITY_FLAGS]
CATEGORICAL = ["room_type", "property_type", "neighbourhood", "municipality"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

# Ці поля є ціною або обчислюються з неї. Потрапити в модель вони не повинні.
LEAKAGE_FIELDS = {
    "price", "price_eur", "price_per_guest", "price_quote_total_price", "price_quote_price_per_night",
    "price_quote_raw", "estimated_revenue_l365d", "estimated_occupancy_l365d", "review_scores_value",
}


def distance_center_km(latitude, longitude):
    if latitude is None or longitude is None or pd.isna(latitude) or pd.isna(longitude):
        return None
    p1, p2 = math.radians(latitude), math.radians(CENTER[0])
    dp, dl = p2 - p1, math.radians(CENTER[1] - longitude)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Додає похідні ознаки й заповнює необов'язкові поля. Жодна ознака не використовує ціну."""
    out = df.copy()
    for col in NUMERIC:
        if col not in out:
            out[col] = np.nan
    for col in BINARY:
        if col not in out:
            out[col] = 0
    for col in CATEGORICAL:
        if col not in out:
            out[col] = "не вказано"
    base = ["accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights", "latitude", "longitude", "host_years",
            "host_listings", "number_of_reviews", "review_scores_rating", "review_scores_location",
            "review_scores_cleanliness", "amenities_count", "checkin_month", "quote_nights"]
    out[base] = out[base].apply(pd.to_numeric, errors="coerce")
    guests = out["accommodates"].replace(0, np.nan)
    out["beds_per_guest"] = out["beds"] / guests
    out["bedrooms_per_guest"] = out["bedrooms"] / guests
    out["baths_per_guest"] = out["bathrooms"] / guests
    out["distance_center_km"] = [distance_center_km(a, b) for a, b in zip(out["latitude"], out["longitude"])]
    out["distance_center_km"] = pd.to_numeric(out["distance_center_km"], errors="coerce")
    return out


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(df)[FEATURES]
