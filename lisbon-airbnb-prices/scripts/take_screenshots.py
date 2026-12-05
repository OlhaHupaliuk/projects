"""Знімає реальні скріншоти запущеного застосунку для звіту (Streamlit і відповіді API)."""
import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost"
OUT = Path(__file__).resolve().parents[1] / "reports" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)


def wait_ready(page):
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=30000)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=30000)
    page.wait_for_timeout(1800)


def shot(page, name):
    # Знімаємо лише вміст вкладки, без порожнього місця зверху і знизу.
    box = page.evaluate("""() => {
        const main = document.querySelector('[data-testid="stMainBlockContainer"]');
        const panels = [...main.querySelectorAll('[role="tabpanel"]')].filter(el => el.offsetParent !== null && !el.hidden);
        const panel = panels[0] || main;
        return {top: main.getBoundingClientRect().top + 60, bottom: panel.getBoundingClientRect().bottom};
    }""")
    viewport = page.viewport_size
    page.screenshot(path=str(OUT / f"{name}.png"), clip={
        "x": 60, "y": box["top"], "width": viewport["width"] - 120,
        "height": min(box["bottom"], viewport["height"]) - box["top"] + 12})
    errors = page.locator('[data-testid="stException"]').count()
    print(name, "| помилок на сторінці:", errors)
    return errors


def open_tab(page, title):
    page.get_by_role("tab", name=title).click()
    wait_ready(page)


def terminal(page, title, text, name, width=1180):
    page.set_viewport_size({"width": width, "height": 60})
    page.set_content("<body style='margin:0;background:#1a1a19;color:#f0efec;font:13px Consolas,monospace'>"
                     f"<div style='padding:10px 16px;color:#c3c2b7'>{title}</div>"
                     f"<pre style='padding:0 16px 12px;margin:0;white-space:pre-wrap'>{text}</pre></body>")
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
    print(name)


def main():
    errors = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1350}, device_scale_factor=1.25)
        page.goto(BASE)
        wait_ready(page)
        page.get_by_label("Ціна в оголошенні, євро (необов'язково)").fill("250")
        page.get_by_label("Ціна в оголошенні, євро (необов'язково)").press("Tab")
        page.get_by_role("button", name="Оцінити").click()
        page.wait_for_selector("text=Оцінка за ніч", timeout=20000)
        wait_ready(page)
        errors += shot(page, "ui_estimate")
        open_tab(page, "Аналіз даних")
        errors += shot(page, "ui_eda")
        open_tab(page, "Якість моделей")
        errors += shot(page, "ui_models")
        open_tab(page, "Моніторинг")
        errors += shot(page, "ui_monitoring")

        payload = {"accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0, "room_type": "Ціле житло",
                   "neighbourhood": "Santa Maria Maior", "checkin_month": 10}
        request = urllib.request.Request(BASE + "/api/predict/price", data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as resp:
            answer = json.dumps(json.loads(resp.read().decode("utf-8")), ensure_ascii=False, indent=2)
        sent = json.dumps(payload, ensure_ascii=False)
        terminal(page, f"POST {BASE}/api/predict/price<br>{sent}", answer, "api_predict", 900)
        ps_file = OUT.parent / "metrics" / "compose_ps.txt"
        if ps_file.exists():
            terminal(page, "$ docker compose ps", ps_file.read_text(encoding="utf-8-sig"), "terminal_compose_ps")
        browser.close()
    print("Усього помилок на сторінках:", errors)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
