"""Наскрізна перевірка розгорнутого медичного сервісу GlucoSense через Nginx."""
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "metrics" / "selfcheck.json"


def req_json(url: str, data: dict | None = None):
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main():
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8082").rstrip("/")
    checks = []

    def add(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("OK   " if ok else "FAIL "), name, f"({detail})" if detail else "")

    code, h = req_json(f"{base}/api/health")
    add("API відповідає через nginx (GET /api/health)", code == 200 and h.get("status") == "healthy", h.get("model_name", ""))
    add("Ансамбль регресії та класифікатори ризику завантажено", bool(h.get("model_loaded")))
    add("Redis підключено", bool(h.get("redis")))
    add("MongoDB підключено", bool(h.get("mongo")))

    code_s, sm = req_json(f"{base}/api/samples/yuwell_3min")
    add("Аналіз 3-хвилинного запису сенсора Yuwell Anytime працює", code_s == 200 and "agp" in sm and "forecast" in sm)

    g_rand = round(3.9 + random.random() * 0.4, 2)
    pt = {
        "glucose_now": g_rand, "lag_15m": 4.8, "lag_30m": 5.5, "lag_45m": 6.1,
        "lag_60m": 6.5, "lag_90m": 6.9, "lag_120m": 7.1, "hour": 3.0,
    }
    code1, p1 = req_json(f"{base}/api/predict/point", pt)
    add("Точковий симулятор прогнозу та попередження гіпоглікемії працює", code1 == 200 and p1.get("advice", {}).get("level") == "hypo_alert")
    add("Перший запит обчислено моделлю (не з кешу)", p1.get("cached") is False)

    code2, p2 = req_json(f"{base}/api/predict/point", pt)
    add("Повторний запит береться з кешу Redis", code2 == 200 and p2.get("cached") is True, f"{p1.get('latency_ms')} мс проти {p2.get('latency_ms')} мс")

    code_mon, mon = req_json(f"{base}/api/monitoring/recent")
    add("Запити записано в журнал MongoDB (GET /api/monitoring/recent)", code_mon == 200 and mon.get("source") == "mongodb" and mon.get("total", 0) >= 2)

    code_bad, bad = req_json(f"{base}/api/analyze/csv", {})
    add("Порожній запит дає код 400 і пояснення помилки", code_bad == 400 and "error" in bad)

    with urllib.request.urlopen(f"{base}/", timeout=15) as ui_resp:
        html = ui_resp.read().decode("utf-8", errors="ignore")
    add("Інтерфейс Streamlit відкривається через nginx", ui_resp.status == 200 and "Streamlit" in html)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(c["ok"] for c in checks), "Деякі перевірки не пройдено!"
    print(f"Усі {len(checks)} перевірок пройдено успішно.")


if __name__ == "__main__":
    main()
