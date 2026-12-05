"""Наскрізна перевірка розгорнутого сервісу прогнозування відтоку клієнтів через Nginx."""
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "metrics" / "selfcheck.json"


def req_json(url: str, data: dict | list | None = None):
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main():
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")
    checks = []

    def add(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("OK   " if ok else "FAIL "), name, f"({detail})" if detail else "")

    code, h = req_json(f"{base}/api/health")
    add("API відповідає через nginx (GET /api/health)", code == 200 and h.get("status") == "healthy", h.get("model_name", ""))
    add("Модель відтоку завантажено", bool(h.get("model_loaded")), h.get("model_name", ""))
    add("Redis підключено", bool(h.get("redis")))
    add("MongoDB підключено", bool(h.get("mongo")))

    code_m, m = req_json(f"{base}/api/metadata")
    add("Метадані та схема ознак доступні (GET /api/metadata)", code_m == 200 and "optimal_threshold" in m, f"поріг: {m.get('optimal_threshold')}")

    unique_id = f"CHK-{uuid.uuid4().hex[:6].upper()}"
    sample = {
        "customerID": unique_id,
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.5, "TotalCharges": 268.5,
    }
    code1, p1 = req_json(f"{base}/api/predict/churn", sample)
    add("Індивідуальний скоринг працює (POST /api/predict/churn)", code1 == 200 and 0 <= p1.get("churn_probability", -1) <= 1, f"ймовірність: {p1.get('churn_probability')}")
    add("Рекомендації утримання згенеровано для клієнта групи ризику", len(p1.get("retention_recommendations", [])) >= 2, f"рекомендацій: {len(p1.get('retention_recommendations', []))}")
    add("Перший запит обчислено моделлю (не з кешу)", p1.get("cached") is False)

    code2, p2 = req_json(f"{base}/api/predict/churn", sample)
    add("Повторний запит береться з кешу Redis", code2 == 200 and p2.get("cached") is True, f"{p1.get('latency_ms')} мс проти {p2.get('latency_ms')} мс")

    code_b, pb = req_json(f"{base}/api/predict/batch", [sample])
    add("Пакетний скоринг працює (POST /api/predict/batch)", code_b == 200 and pb.get("total_processed") == 1)

    code_mon, mon = req_json(f"{base}/api/monitoring/recent")
    add("Запити записано в журнал MongoDB (GET /api/monitoring/recent)", code_mon == 200 and mon.get("source") == "mongodb" and mon.get("total", 0) >= 2, f"усього записів: {mon.get('total')}")

    code_bad, bad = req_json(f"{base}/api/predict/churn", {"MonthlyCharges": -50})
    add("Неправильні дані дають код 400 і пояснення помилки", code_bad == 400 and "error" in bad)

    code_404, _ = req_json(f"{base}/api/unknown_route")
    add("Невідомий маршрут повертає код 404", code_404 == 404)

    with urllib.request.urlopen(f"{base}/", timeout=15) as ui_resp:
        html = ui_resp.read().decode("utf-8", errors="ignore")
    add("Інтерфейс Streamlit відкривається через nginx", ui_resp.status == 200 and "Streamlit" in html)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(c["ok"] for c in checks), "Деякі перевірки не пройдено!"
    print(f"Усі {len(checks)} перевірок пройдено успішно.")


if __name__ == "__main__":
    main()
