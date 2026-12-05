"""Наскрізна перевірка запущеного стеку через nginx. Запуск: python scripts/selfcheck.py [базова адреса]

Результат записується в reports/metrics/selfcheck.json.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost"
ROOT = Path(__file__).resolve().parents[1]
results = []
LISTING = {"accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0, "room_type": "Ціле житло",
           "neighbourhood": "Santa Maria Maior", "property_type": "Entire rental unit", "checkin_month": 10}


def call(path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    print(("ПРОЙДЕНО " if ok else "ПОМИЛКА  ") + name + (f" | {detail}" if detail else ""))


status, body = call("/api/health")
health = json.loads(body)
check("API відповідає через nginx (GET /api/health)", status == 200 and health["status"] == "ok", body.strip())
check("Модель завантажено", health["model_loaded"], health["model"])
check("Redis підключено", health["redis"])
check("MongoDB підключено", health["mongo"])

status, body = call("/api/metadata")
meta = json.loads(body)
check("Довідники районів і типів доступні (GET /api/metadata)", status == 200 and len(meta["neighbourhoods"]) > 100, f"районів: {len(meta['neighbourhoods'])}")

# Унікальні параметри, щоб перший запит точно не взявся з кешу попереднього запуску.
unique = {**LISTING, "number_of_reviews": __import__("random").randint(1000, 9999)}
status, first_body = call("/api/predict/price", unique)
first = json.loads(first_body)
check("Оцінка ціни працює (POST /api/predict/price)", status == 200 and 20 <= first["predicted_price_eur"] <= 1000,
      f"{first.get('predicted_price_eur')} євро, діапазон {first.get('price_range_eur')}")
check("Діапазон містить оцінку", first["price_range_eur"]["min"] <= first["predicted_price_eur"] <= first["price_range_eur"]["max"])
check("Перший запит не з кешу", first["cached"] is False)
_, second_body = call("/api/predict/price", unique)
second = json.loads(second_body)
check("Повторний запит береться з кешу Redis", second["cached"] is True, f"{first['latency_ms']} мс проти {second['latency_ms']} мс")

_, verdict_body = call("/api/predict/price", {**LISTING, "asking_price_eur": 5000})
check("Завищена ціна розпізнається", json.loads(verdict_body).get("asking_verdict") == "завищена")

status, body = call("/api/monitoring/recent?limit=5")
log_rows = json.loads(body)
ids = {row["request_id"] for row in log_rows["items"]}
check("Запити записано в журнал MongoDB", status == 200 and second["request_id"] in ids, f"усього записів: {log_rows['total']}")

status, body = call("/api/predict/price", {**LISTING, "neighbourhood": "Київ"})
check("Неправильні дані дають код 400 і зрозуміле пояснення", status == 400 and "neighbourhood" in body, body.strip())
status, _ = call("/api/nope")
check("Невідомий маршрут дає код 404", status == 404)
status, body = call("/")
check("Інтерфейс Streamlit відкривається через nginx", status == 200 and "<html" in body.lower())
status, body = call("/_stcore/health")
check("Сервер Streamlit працює", status == 200 and "ok" in body)

out = ROOT / "reports" / "metrics" / "selfcheck.json"
out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
failed = [r for r in results if not r["ok"]]
print(f"\nПройдено {len(results) - len(failed)} із {len(results)}")
sys.exit(1 if failed else 0)
