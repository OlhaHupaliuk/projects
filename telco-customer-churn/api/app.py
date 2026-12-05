"""
Flask REST API for Customer Churn Prediction (with Redis Cache & MongoDB Request Journal).
Course: Data Analysis Systems Design (Pavlyshenko B.M.)
Student: Hupaliuk Olha, FeI-46
"""

import datetime
import hashlib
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

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ml.features import engineer_features, generate_retention_recommendations, calculate_potential_revenue_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn_api")

app = Flask(__name__)
app.json.ensure_ascii = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'churn_model.joblib')
META_PATH = os.path.join(BASE_DIR, 'models', 'metadata.json')
EDA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'eda_summary.json')

CACHE_TTL = 3600
API_VERSION = "1.0.0"
STARTED = time.time()

RECENT_PREDICTIONS = []
MAX_RECENT = 100

model = None
metadata = {}
eda_summary = {}

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        log.info("Churn model loaded successfully.")
    if os.path.exists(META_PATH):
        with open(META_PATH, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    if os.path.exists(EDA_PATH):
        with open(EDA_PATH, 'r', encoding='utf-8') as f:
            eda_summary = json.load(f)
except Exception as e:
    log.warning("Initialization warning: %s", e)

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


def log_prediction_record(record: dict) -> None:
    RECENT_PREDICTIONS.insert(0, dict(record))
    if len(RECENT_PREDICTIONS) > MAX_RECENT:
        RECENT_PREDICTIONS.pop()

    if _mongo is not None:
        try:
            doc = dict(record)
            doc["ts_dt"] = datetime.datetime.now(datetime.timezone.utc)
            _mongo.telcochurn.requests.insert_one(doc)
        except PyMongoError as exc:
            log.warning("MongoDB write warning: %s", type(exc).__name__)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy' if model is not None else 'degraded',
        'version': API_VERSION,
        'uptime_s': round(time.time() - STARTED, 1),
        'model_loaded': model is not None,
        'model_name': metadata.get('model_name', 'Unknown'),
        'redis': _redis_ok(),
        'mongo': _mongo_ok(),
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
    })


@app.route('/metadata', methods=['GET'])
def get_metadata():
    if not metadata:
        return jsonify({'error': 'Metadata not available'}), 503
    return jsonify({
        'model_name': metadata.get('model_name'),
        'algorithm': metadata.get('algorithm'),
        'optimal_threshold': metadata.get('optimal_threshold', 0.5),
        'optimal_threshold_metrics': metadata.get('optimal_threshold_metrics', {}),
        'best_params': metadata.get('best_params', {}),
        'metrics_test': metadata.get('metrics_test', {}),
        'cv_results': metadata.get('cv_results', {}),
        'allowed_values': metadata.get('allowed_values', {}),
        'feature_names': metadata.get('feature_names', []),
        'top_features': metadata.get('top_features', [])
    })


@app.route('/stats/summary', methods=['GET'])
def get_stats():
    return jsonify({
        'eda_summary': eda_summary,
        'model_metrics': metadata.get('metrics_test', {}),
        'models_comparison': metadata.get('all_models_eval', {}),
        'cv_results': metadata.get('cv_results', {}),
        'optimal_threshold_metrics': metadata.get('optimal_threshold_metrics', {})
    })


@app.route('/predict/churn', methods=['POST'])
def predict_churn():
    t0 = time.perf_counter()
    if model is None:
        return jsonify({'error': 'Model is not trained or loaded'}), 503

    try:
        payload = request.get_json(force=True, silent=True)
        if not payload:
            return jsonify({'error': 'Missing JSON payload'}), 400

        if isinstance(payload, list):
            payload = payload[0]
        if not isinstance(payload, dict):
            return jsonify({'error': 'Expected JSON object with customer attributes'}), 400

        if 'MonthlyCharges' in payload:
            mc = payload['MonthlyCharges']
            if not isinstance(mc, (int, float)) or isinstance(mc, bool) or mc < 0 or mc > 10000:
                return jsonify({'error': 'MonthlyCharges must be a non-negative number'}), 400
        if 'tenure' in payload:
            tn = payload['tenure']
            if not isinstance(tn, (int, float)) or isinstance(tn, bool) or tn < 0 or tn > 1200:
                return jsonify({'error': 'tenure must be between 0 and 1200 months'}), 400

        canon = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        cache_key = "churn:" + hashlib.sha1(canon.encode("utf-8")).hexdigest()
        cached_val = cache_get(cache_key)
        cached = cached_val is not None

        if cached_val is None:
            df_input = pd.DataFrame([payload])
            if 'TotalCharges' not in df_input.columns or pd.isna(df_input['TotalCharges'].iloc[0]):
                df_input['TotalCharges'] = df_input.get('MonthlyCharges', 50.0) * df_input.get('tenure', 1)

            q75 = float(metadata.get('monthly_charges_q75', eda_summary.get('monthly_charges_q75', 89.85)))
            df_feat = engineer_features(df_input, monthly_charges_q75=q75)

            feature_cols = metadata.get('feature_names', [])
            for c in feature_cols:
                if c not in df_feat.columns:
                    df_feat[c] = 0

            X = df_feat[feature_cols]
            proba = float(model.predict_proba(X)[0, 1])
            opt_thresh = float(metadata.get('optimal_threshold', 0.5))

            is_churn = bool(proba >= opt_thresh)
            risk_level = 'High' if proba >= 0.6 else ('Medium' if proba >= opt_thresh else 'Low')
            monthly = float(payload.get('MonthlyCharges', 0))
            potential_loss = round(monthly * 12.0, 2) if is_churn else 0.0
            recommendations = generate_retention_recommendations(payload, proba, threshold=opt_thresh)

            cached_val = {
                'churn_probability': round(proba, 4),
                'churn_prediction': is_churn,
                'risk_level': risk_level,
                'threshold_used': opt_thresh,
                'monthly_charges': monthly,
                'potential_annual_loss': potential_loss,
                'retention_recommendations': recommendations,
            }
            cache_set(cache_key, cached_val)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        req_id = uuid.uuid4().hex[:12]
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

        result = {
            **cached_val,
            'cached': cached,
            'latency_ms': latency_ms,
            'request_id': req_id,
            'timestamp': now_iso,
        }

        record = {
            **result,
            'customerID': payload.get('customerID', f"CUST-{req_id[:6].upper()}"),
            'contract': payload.get('Contract', 'Unknown'),
            'tenure': payload.get('tenure', 0),
        }
        log_prediction_record(record)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    if model is None:
        return jsonify({'error': 'Model is not trained or loaded'}), 503

    try:
        payload = request.get_json(force=True, silent=True)
        if not payload or not isinstance(payload, list):
            return jsonify({'error': 'Expected JSON list of customer objects'}), 400

        df_input = pd.DataFrame(payload)
        q75 = float(metadata.get('monthly_charges_q75', eda_summary.get('monthly_charges_q75', 89.85)))
        df_feat = engineer_features(df_input, monthly_charges_q75=q75)

        feature_cols = metadata.get('feature_names', [])
        for c in feature_cols:
            if c not in df_feat.columns:
                df_feat[c] = 0

        X = df_feat[feature_cols]
        probas = model.predict_proba(X)[:, 1]
        opt_thresh = float(metadata.get('optimal_threshold', 0.5))

        results = []
        for i, row in df_input.iterrows():
            p = float(probas[i])
            is_c = bool(p >= opt_thresh)
            rec = generate_retention_recommendations(row.to_dict(), p, threshold=opt_thresh)
            results.append({
                'customerID': row.get('customerID', f"CUST-{i}"),
                'churn_probability': round(p, 4),
                'churn_prediction': is_c,
                'risk_level': 'High' if p >= 0.6 else ('Medium' if p >= opt_thresh else 'Low'),
                'retention_recommendations': rec
            })

        total_potential_loss = calculate_potential_revenue_loss(df_input, probas, threshold=opt_thresh)

        return jsonify({
            'total_processed': len(results),
            'churn_count': sum(1 for r in results if r['churn_prediction']),
            'total_potential_loss': round(total_potential_loss, 2),
            'predictions': results
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/monitoring/recent', methods=['GET'])
def get_recent():
    limit = min(int(request.args.get('limit', 20)), 100)
    if _mongo is not None:
        try:
            col = _mongo.telcochurn.requests
            rows = list(col.find({}, {"_id": 0, "ts_dt": 0}).sort("ts_dt", -1).limit(limit))
            total = col.count_documents({})
            return jsonify({
                'count': len(rows),
                'total': total,
                'source': 'mongodb',
                'recent_predictions': rows
            })
        except PyMongoError as exc:
            log.warning("MongoDB read warning: %s", type(exc).__name__)

    return jsonify({
        'count': len(RECENT_PREDICTIONS[:limit]),
        'total': len(RECENT_PREDICTIONS),
        'source': 'memory',
        'recent_predictions': RECENT_PREDICTIONS[:limit]
    })


@app.errorhandler(404)
def not_found(_):
    return jsonify({'error': 'Endpoint not found'}), 404


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
