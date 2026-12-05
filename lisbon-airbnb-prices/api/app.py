"""REST API сервісу оцінки ціни короткострокової оренди житла в Лісабоні.

Redis кешує відповіді, MongoDB зберігає журнал запитів. Якщо якесь із цих
сховищ недоступне, сервіс далі відповідає, а стан видно в /health.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from redis import Redis
from redis.exceptions import RedisError

BASE_DIR = Path(os.environ.get("APP_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
from ml.features import BINARY, model_frame  # noqa: E402

MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "reports" / "metrics"
CACHE_TTL = 3600
API_VERSION = "1.0.0"
STARTED = time.time()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")
app = Flask(__name__)
app.json.ensure_ascii = False


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


MODEL = joblib.load(MODEL_DIR / "price_model.joblib") if (MODEL_DIR / "price_model.joblib").exists() else None
META = _load_json(MODEL_DIR / "metadata.json")
MODEL_METRICS = _load_json(METRICS_DIR / "model_metrics.json")
EDA = _load_json(METRICS_DIR / "eda_summary.json")

_redis = Redis.from_url(os.environ["REDIS_URL"], socket_timeout=1, socket_connect_timeout=1, decode_responses=True) \
    if os.environ.get("REDIS_URL") else None
_mongo = MongoClient(os.environ["MONGO_URL"], serverSelectionTimeoutMS=1000) if os.environ.get("MONGO_URL") else None

REQUIRED_RANGES = {"accommodates": (1, 16), "bedrooms": (0, 50), "beds": (0, 50), "bathrooms": (0, 20)}
OPTIONAL_RANGES = {"minimum_nights": (1, 30), "checkin_month": (1, 12), "quote_nights": (1, 27), "host_years": (0, 30),
                   "host_listings": (1, 1000), "number_of_reviews": (0, 10000), "review_scores_rating": (1, 5),
                   "review_scores_location": (1, 5), "review_scores_cleanliness": (1, 5), "amenities_count": (0, 200)}


def cache_get(key: str):
    if _redis is None:
        return None
    try:
        value = _redis.get(key)
        return json.loads(value) if value else None
    except RedisError as e:
        log.warning("Redis недоступний: %s", type(e).__name__)
        return None


def cache_set(key: str, value: dict) -> None:
    if _redis is None:
        return
    try:
        _redis.setex(key, CACHE_TTL, json.dumps(value, ensure_ascii=False))
    except RedisError as e:
        log.warning("Redis недоступний: %s", type(e).__name__)


def log_request(payload: dict, result: dict, latency_ms: float, cached: bool) -> str:
    request_id = uuid.uuid4().hex[:12]
    if _mongo is not None:
        try:
            _mongo.lisbonprice.requests.insert_one({
                "request_id": request_id, "payload": payload, "predicted_price_eur": result.get("predicted_price_eur"),
                "latency_ms": round(latency_ms, 2), "cached": cached, "ts": datetime.now(timezone.utc),
            })
        except PyMongoError as e:
            log.warning("MongoDB недоступна: %s", type(e).__name__)
    return request_id


def error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(payload) -> str | None:
    if not isinstance(payload, dict):
        return "Очікується JSON із параметрами житла"
    for field, (low, high) in REQUIRED_RANGES.items():
        if not is_number(payload.get(field)):
            return f"Поле {field} обов'язкове і має бути числом"
        if not low <= payload[field] <= high:
            return f"Поле {field} має бути в межах від {low} до {high}"
    for field, (low, high) in OPTIONAL_RANGES.items():
        value = payload.get(field)
        if value is not None and (not is_number(value) or not low <= value <= high):
            return f"Поле {field} має бути числом від {low} до {high}"
    if payload.get("room_type") not in META["room_types"]:
        return "Поле room_type має бути одним із: " + ", ".join(META["room_types"])
    if payload.get("neighbourhood") not in META["neighbourhoods"]:
        return "Поле neighbourhood містить невідомий район, список є в /metadata"
    for field in BINARY:
        if payload.get(field) not in (None, 0, 1):
            return f"Поле {field} має бути 0 або 1"
    if payload.get("asking_price_eur") is not None and (not is_number(payload["asking_price_eur"]) or payload["asking_price_eur"] <= 0):
        return "Поле asking_price_eur має бути додатним числом"
    return None


def predict(payload: dict) -> dict:
    place = META["neighbourhoods"][payload["neighbourhood"]]
    row = {k: v for k, v in payload.items() if k != "asking_price_eur"}
    row.setdefault("latitude", place["latitude"])
    row.setdefault("longitude", place["longitude"])
    row["municipality"] = place["municipality"]
    log_price = float(MODEL.predict(model_frame(pd.DataFrame([row])))[0])
    band = META["interval_log"]
    price = float(np.expm1(log_price))
    low, high = float(np.expm1(log_price + band["low"])), float(np.expm1(log_price + band["high"]))
    result = {
        "predicted_price_eur": round(price),
        "price_range_eur": {"min": round(low), "max": round(high)},
        "range_nominal_pct": band["nominal_pct"],
        "range_test_coverage_pct": round(band["test_coverage_pct"], 1),
        "currency": "EUR", "model": META["model_name"], "municipality": place["municipality"],
    }
    asking = payload.get("asking_price_eur")
    if asking:
        result["asking_price_eur"] = asking
        result["asking_verdict"] = "завищена" if asking > high else ("занижена" if asking < low else "у межах діапазону")
    return result


@app.get("/health")
def health():
    redis_ok, mongo_ok = False, False
    if _redis is not None:
        try:
            redis_ok = bool(_redis.ping())
        except RedisError:
            pass
    if _mongo is not None:
        try:
            _mongo.admin.command("ping")
            mongo_ok = True
        except PyMongoError:
            pass
    return jsonify({"status": "ok", "version": API_VERSION, "uptime_s": round(time.time() - STARTED, 1),
                    "redis": redis_ok, "mongo": mongo_ok, "model_loaded": MODEL is not None,
                    "model": META["model_name"] if META else None})


@app.get("/metadata")
def metadata():
    if META is None:
        return error("Модель ще не навчена", 503)
    return jsonify({"room_types": META["room_types"], "property_types": META["property_types"],
                    "neighbourhoods": sorted(META["neighbourhoods"]), "snapshot": META["snapshot"], "currency": META["currency"]})


@app.get("/stats/summary")
def stats_summary():
    return jsonify({"eda": EDA, "model": MODEL_METRICS})


@app.post("/predict/price")
def predict_price():
    started = time.perf_counter()
    if MODEL is None:
        return error("Модель ще не навчена", 503)
    payload = request.get_json(silent=True)
    problem = validate(payload)
    if problem:
        return error(problem)
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    key = "price:" + hashlib.sha1(canon.encode("utf-8")).hexdigest()
    result = cache_get(key)
    cached = result is not None
    if result is None:
        result = predict(payload)
        cache_set(key, result)
    latency = (time.perf_counter() - started) * 1000
    request_id = log_request(payload, result, latency, cached)
    return jsonify({**result, "cached": cached, "request_id": request_id, "latency_ms": round(latency, 2)})


@app.get("/monitoring/recent")
def recent_requests():
    if _mongo is None:
        return error("MongoDB не налаштована", 503)
    limit = min(request.args.get("limit", default=20, type=int), 100)
    try:
        collection = _mongo.lisbonprice.requests
        rows = list(collection.find({}, {"_id": 0}).sort("ts", -1).limit(limit))
        total = collection.count_documents({})
    except PyMongoError as e:
        return error(f"MongoDB недоступна: {type(e).__name__}", 503)
    for row in rows:
        row["ts"] = row["ts"].isoformat(timespec="seconds")
    return jsonify({"total": total, "items": rows})


@app.errorhandler(404)
def not_found(_):
    return error("Маршрут не знайдено", 404)


@app.errorhandler(Exception)
def unexpected(e):
    log.exception("Необроблена помилка: %s", type(e).__name__)
    return error("Внутрішня помилка сервісу", 500)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
