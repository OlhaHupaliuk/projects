"""Завантажує знімок оголошень Лісабона з Inside Airbnb (реєстрація не потрібна)."""
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
SNAPSHOT = "2026-09-19"
URL = f"https://data.insideairbnb.com/portugal/lisbon/lisbon/{SNAPSHOT}/data/listings.csv.gz"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "listings.csv.gz"


def main():
    if TARGET.exists():
        print("Файл уже є:", TARGET.name, TARGET.stat().st_size, "байт")
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        TARGET.write_bytes(response.read())
    print("Завантажено:", TARGET.name, TARGET.stat().st_size, "байт")


if __name__ == "__main__":
    main()
