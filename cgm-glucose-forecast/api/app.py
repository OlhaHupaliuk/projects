"""Flask REST API for Continuous Glucose Monitoring (CGM) Forecasting & AGP Clinical Analytics."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
import sys
import time
import uuid

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

try:
    from redis import Redis
    from redis.exceptions import RedisError
except ImportError:
    Redis = None
    RedisError = Exception

try:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError
except ImportError:
    MongoClient = None
    PyMongoError = Exception

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from ml.features import (
    FEATURE_NAMES,
    build_lag_features,
    compute_agp_metrics,
    compute_medical_risk_index,
    generate_clinical_advice,
    parse_cgm_dataframe,
    resample_to_15min_grid,
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
SAMPLE_DIR = os.path.join(DATA_DIR, "sample_patients")
METRIC_DIR = os.path.join(BASE_DIR, "reports", "metrics")

CACHE_TTL = 3600
API_VERSION = "1.0.0"
STARTED = time.time()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cgm_api")

app = Flask(__name__)
app.json.ensure_ascii = False

bundle = joblib.load(os.path.join(MODEL_DIR, "cgm_bundle.joblib"))
with open(os.path.join(MODEL_DIR, "metadata.json"), "r", encoding="utf-8") as f:
    MODEL_METADATA = json.load(f)
with open(os.path.join(DATA_DIR, "eda_summary.json"), "r", encoding="utf-8") as f:
    EDA_SUMMARY = json.load(f)
with open(os.path.join(METRIC_DIR, "model_comparison.json"), "r", encoding="utf-8") as f:
    MODEL_COMPARISON = json.load(f)
with open(os.path.join(SAMPLE_DIR, "sample_manifest.json"), "r", encoding="utf-8") as f:
    SAMPLE_MANIFEST = json.load(f)

RECENT_LOGS: list[dict] = []

_redis = (
    Redis.from_url(os.environ["REDIS_URL"], socket_timeout=1, socket_connect_timeout=1, decode_responses=True)
    if (Redis is not None and os.environ.get("REDIS_URL"))
    else None
)
_mongo = (
    MongoClient(os.environ["MONGO_URL"], serverSelectionTimeoutMS=1000)
    if (MongoClient is not None and os.environ.get("MONGO_URL"))
    else None
)


def _redis_ok() -> bool:
    if _redis is None:
        return False
    try:
        return bool(_redis.ping())
    except RedisError:
        return False


def _mongo_ok() -> bool:
    if _mongo is None:
        return False
    try:
        _mongo.admin.command("ping")
        return True
    except PyMongoError:
        return False


def cache_get(key: str):
    if _redis is None:
        return None
    try:
        val = _redis.get(key)
        return json.loads(val) if val else None
    except RedisError as exc:
        log.warning("Redis read warning: %s", type(exc).__name__)
        return None


def cache_set(key: str, value: dict) -> None:
    if _redis is None:
        return
    try:
        _redis.setex(key, CACHE_TTL, json.dumps(value, ensure_ascii=False))
    except RedisError as exc:
        log.warning("Redis write warning: %s", type(exc).__name__)


def score_feature_row(X_row: np.ndarray, g_now: float) -> dict:
    reg30 = bundle["reg_30m"]
    reg60 = bundle["reg_60m"]
    hypo_clf = bundle["hypo_clf"]
    hyper_clf = bundle["hyper_clf"]
    intervals = bundle["intervals"]

    p30 = float(np.clip(reg30.predict(X_row)[0], 1.8, 30.0))
    p60 = float(np.clip(reg60.predict(X_row)[0], 1.8, 30.0))
    hypo_p = float(hypo_clf.predict_proba(X_row)[0, 1])
    hyper_p = float(hyper_clf.predict_proba(X_row)[0, 1])

    advice = generate_clinical_advice(g_now, p30, p60, hypo_p, hyper_p)
    return {
        "glucose_now_mmol": round(g_now, 2),
        "pred_30m_mmol": round(p30, 2),
        "pred_60m_mmol": round(p60, 2),
        "range_30m_mmol": {
            "min": round(max(1.8, p30 + intervals["30m"]["q05"]), 2),
            "max": round(min(30.0, p30 + intervals["30m"]["q95"]), 2),
        },
        "range_60m_mmol": {
            "min": round(max(1.8, p60 + intervals["60m"]["q05"]), 2),
            "max": round(min(30.0, p60 + intervals["60m"]["q95"]), 2),
        },
        "hypo_prob_60m": round(hypo_p, 4),
        "hyper_prob_60m": round(hyper_p, 4),
        "advice": advice,
    }


def log_inference(source: str, forecast: dict, latency_ms: float = 0.0, cached: bool = False) -> str:
    req_id = uuid.uuid4().hex[:12]
    entry = {
        "request_id": req_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": source,
        "glucose_now": forecast["glucose_now_mmol"],
        "pred_30m": forecast["pred_30m_mmol"],
        "pred_60m": forecast["pred_60m_mmol"],
        "hypo_prob": forecast["hypo_prob_60m"],
        "hyper_prob": forecast["hyper_prob_60m"],
        "status": forecast["advice"]["level"],
        "cached": cached,
        "latency_ms": round(latency_ms, 2),
    }
    RECENT_LOGS.insert(0, entry)
    del RECENT_LOGS[50:]

    if _mongo is not None:
        try:
            doc = dict(entry)
            doc["ts_dt"] = datetime.now(timezone.utc)
            _mongo.glucosense.requests.insert_one(doc)
        except PyMongoError as exc:
            log.warning("MongoDB write warning: %s", type(exc).__name__)
    return req_id


def analyze_clean_trace(clean_df: pd.DataFrame, source_label: str) -> dict:
    t0 = time.perf_counter()
    agp = compute_agp_metrics(clean_df)
    grid = resample_to_15min_grid(clean_df)
    feats = build_lag_features(grid, include_targets=False)
    if feats.empty:
        raise ValueError("Для побудови прогнозу потрібна безперервна серія щонайменше за 2 години.")

    last_row = feats.iloc[-1]
    X_last = last_row[FEATURE_NAMES].to_numpy(dtype=np.float32).reshape(1, -1)
    g_now = float(last_row["glucose_now"])
    last_ts = last_row["timestamp"]

    forecast = score_feature_row(X_last, g_now)
    forecast["reference_timestamp"] = last_ts.strftime("%Y-%m-%d %H:%M:%S")
    forecast["ts_30m"] = (last_ts + pd.Timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S")
    forecast["ts_60m"] = (last_ts + pd.Timedelta(minutes=60)).strftime("%Y-%m-%d %H:%M:%S")
    forecast["delta_15m_mmol"] = round(float(last_row["delta_15m"]), 2)
    forecast["roc_15m_mmol_min"] = round(float(last_row["roc_15m"]), 4)

    recent_grid = grid.tail(288).copy()
    trace_points = [
        {"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "glucose_mmol": float(val)}
        for ts, val in zip(recent_grid["timestamp"], recent_grid["glucose_mmol"])
    ]

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    req_id = log_inference(source_label, forecast, latency_ms=latency_ms, cached=False)
    forecast["latency_ms"] = latency_ms
    forecast["request_id"] = req_id
    forecast["cached"] = False
    return {
        "agp": agp,
        "forecast": forecast,
        "trace": trace_points,
    }


def read_flexible_csv(csv_text: str) -> pd.DataFrame:
    sample_lines = [ln for ln in csv_text.splitlines()[:10] if ln.strip()]
    header_line = sample_lines[0] if sample_lines else ""
    sep = ";" if header_line.count(";") > header_line.count(",") else ("\t" if "\t" in header_line else ",")
    return pd.read_csv(io.StringIO(csv_text), sep=sep)


@app.get("/health")
def health():
    return jsonify({
        "status": "healthy",
        "version": API_VERSION,
        "uptime_s": round(time.time() - STARTED, 1),
        "model_loaded": bundle is not None,
        "model_name": MODEL_METADATA.get("champion_model", "Ансамбль LightGBM + XGBoost"),
        "redis": _redis_ok(),
        "mongo": _mongo_ok(),
        "n_samples": len(SAMPLE_MANIFEST),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.get("/metadata")
def metadata():
    return jsonify(MODEL_METADATA)


@app.get("/stats/summary")
def stats_summary():
    return jsonify({
        "eda": EDA_SUMMARY,
        "model_comparison": MODEL_COMPARISON,
        "sample_patients": SAMPLE_MANIFEST,
    })


@app.get("/samples/<sample_id>")
def get_sample(sample_id: str):
    t0 = time.perf_counter()
    item = next((x for x in SAMPLE_MANIFEST if x["id"] == sample_id), None)
    if not item:
        return jsonify({"error": f"Sample {sample_id} not found"}), 404

    cache_key = f"cgm:sample:{sample_id}"
    cached_val = cache_get(cache_key)
    if cached_val is not None:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        fc = dict(cached_val["forecast"])
        req_id = log_inference(f"sample:{sample_id}", fc, latency_ms=latency_ms, cached=True)
        fc["cached"] = True
        fc["latency_ms"] = latency_ms
        fc["request_id"] = req_id
        return jsonify({**cached_val, "forecast": fc})

    fpath = os.path.join(SAMPLE_DIR, item["filename"])
    with open(fpath, "r", encoding="utf-8") as f:
        csv_text = f.read()
    df_raw = read_flexible_csv(csv_text)
    clean_df = parse_cgm_dataframe(df_raw)
    analysis = analyze_clean_trace(clean_df, source_label=f"sample:{sample_id}")
    payload_out = {
        "sample": item,
        "csv_preview": csv_text[:2500],
        **analysis,
    }
    cache_set(cache_key, payload_out)
    return jsonify(payload_out)


@app.post("/analyze/csv")
def analyze_csv():
    try:
        payload = request.get_json(force=True, silent=True) or {}
        if "csv_text" in payload and payload["csv_text"]:
            df_raw = read_flexible_csv(str(payload["csv_text"]))
        elif "records" in payload and isinstance(payload["records"], list):
            df_raw = pd.DataFrame(payload["records"])
        else:
            return jsonify({"error": "Очікується поле csv_text або список records"}), 400

        clean_df = parse_cgm_dataframe(df_raw)
        res = analyze_clean_trace(clean_df, source_label=str(payload.get("source", "uploaded_csv")))
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/predict/point")
def predict_point():
    t0 = time.perf_counter()
    try:
        payload = request.get_json(force=True, silent=True) or {}
        g_now = float(payload.get("glucose_now", 6.2))
        lag_15 = float(payload.get("lag_15m", g_now))
        lag_30 = float(payload.get("lag_30m", lag_15))
        lag_45 = float(payload.get("lag_45m", lag_30))
        lag_60 = float(payload.get("lag_60m", lag_45))
        lag_90 = float(payload.get("lag_90m", lag_60))
        lag_120 = float(payload.get("lag_120m", lag_90))
        hour = float(payload.get("hour", 14.0))

        canon = json.dumps([round(x, 3) for x in (g_now, lag_15, lag_30, lag_45, lag_60, lag_90, lag_120, hour)])
        cache_key = "cgm:point:" + hashlib.sha1(canon.encode("utf-8")).hexdigest()
        cached_val = cache_get(cache_key)
        cached = cached_val is not None

        if cached_val is None:
            w60 = np.array([g_now, lag_15, lag_30, lag_45], dtype=float)
            w120 = np.array([g_now, lag_15, lag_30, lag_45, lag_60, lag_90, lag_120], dtype=float)
            delta_15 = g_now - lag_15
            delta_30 = g_now - lag_30
            roc_15 = delta_15 / 15.0
            accel_30 = g_now - 2.0 * lag_15 + lag_30
            roll_mean_60 = float(np.mean(w60))
            roll_std_60 = float(np.std(w60, ddof=1)) if len(w60) > 1 else 0.0
            roll_min_120 = float(np.min(w120))
            roll_max_120 = float(np.max(w120))
            h_sin = float(np.sin(2.0 * np.pi * hour / 24.0))
            h_cos = float(np.cos(2.0 * np.pi * hour / 24.0))
            med_risk = float(compute_medical_risk_index(
                np.array([g_now]), np.array([roc_15]), np.array([roll_std_60]), np.array([hour])
            )[0])

            X_row = np.array([[
                g_now, lag_15, lag_30, lag_45, lag_60, lag_90, lag_120,
                delta_15, delta_30, roc_15, accel_30,
                roll_mean_60, roll_std_60, roll_min_120, roll_max_120,
                h_sin, h_cos, med_risk,
            ]], dtype=np.float32)

            cached_val = score_feature_row(X_row, g_now)
            cached_val["delta_15m_mmol"] = round(delta_15, 2)
            cached_val["roc_15m_mmol_min"] = round(roc_15, 4)
            cached_val["medical_risk_index"] = med_risk
            cache_set(cache_key, cached_val)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        req_id = log_inference("manual_simulator", cached_val, latency_ms=latency_ms, cached=cached)
        return jsonify({**cached_val, "cached": cached, "latency_ms": latency_ms, "request_id": req_id})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/monitoring/recent")
def monitoring_recent():
    limit = min(int(request.args.get("limit", 30)), 100)
    if _mongo is not None:
        try:
            col = _mongo.glucosense.requests
            rows = list(col.find({}, {"_id": 0, "ts_dt": 0}).sort("ts_dt", -1).limit(limit))
            total = col.count_documents({})
            return jsonify({"count": len(rows), "total": total, "source": "mongodb", "items": rows})
        except PyMongoError as exc:
            log.warning("MongoDB read warning: %s", type(exc).__name__)
    return jsonify({"count": len(RECENT_LOGS[:limit]), "total": len(RECENT_LOGS), "source": "memory", "items": RECENT_LOGS[:limit]})


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Endpoint not found"}), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
