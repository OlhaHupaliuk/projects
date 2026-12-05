"""Очищує знімок Inside Airbnb. Результат: data/processed/listings_clean.csv і cleaning_report.json.

До результату не потрапляють імена, посилання і тексти оголошень, а номер хоста
замінено умовним номером групи: він потрібен лише для правильного розбиття даних.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "listings.csv.gz"
OUT = ROOT / "data" / "processed"

# У вихідному файлі з назв зникли літери з діакритикою, тому відновлюємо їх.
NAME_FIXES = [
    (r"\bSo\b", "São"), (r"Alcntara", "Alcântara"), (r"Misericrdia", "Misericórdia"), (r"Antnio", "António"),
    (r"Belm", "Belém"), (r"Frana", "França"), (r"Naes", "Nações"), (r"Lourinh\b", "Lourinhã"),
    (r"^guas Livres", "Águas Livres"), (r"Algs", "Algés"), (r"Cacm", "Cacém"), (r"Massam\b", "Massamá"),
    (r"Sacavm", "Sacavém"), (r"Pvoa", "Póvoa"), (r"Encarnao", "Encarnação"), (r"Mina de gua", "Mina de Água"),
    (r"Fames", "Famões"), (r"Fanhes", "Fanhões"), (r"Arranh\b", "Arranhó"), (r"Algueiro", "Algueirão"),
    (r"Apelao", "Apelação"), (r"Cabea", "Cabeça"), (r"Estvo", "Estêvão"), (r"\bPro\b", "Pêro"),
    (r"Rosrio", "Rosário"), (r"Julio", "Julião"), (r"\bPao\b", "Paço"), (r"Caneas", "Caneças"),
    (r"Agrao", "Agraço"), (r"Abrao", "Abraão"), (r"\bAnto\b", "Antão"), (r"Adrio", "Adrião"),
    (r"Joo\b", "João"), (r"Brbara", "Bárbara"), (r"Paraso", "Paraíso"), (r"Gals\b", "Galés"),
    (r"Maussa", "Maçussa"), (r"Mataces", "Matacães"), (r" De ", " de "), (r" Dos ", " dos "),
]
ROOM_TYPES = {"Entire home/apt": "Ціле житло", "Private room": "Приватна кімната",
              "Hotel room": "Готельний номер", "Shared room": "Спільна кімната"}
AMENITIES = {
    "has_ac": r"^(air conditioning|central air conditioning|.*split type ductless)", "has_pool": r"\bpool\b(?! view)",
    "has_dishwasher": r"^dishwasher", "has_washer": r"washer", "has_elevator": r"^elevator",
    "has_parking": r"(free|paid).*(parking|garage|carport)", "has_balcony": r"patio or balcony|^balcony",
    "has_workspace": r"workspace", "has_hot_tub": r"hot tub", "has_gym": r"\bgym\b|exercise equipment",
    "has_sea_view": r"sea view|ocean view|beach view", "has_river_view": r"river view",
    "is_waterfront": r"waterfront|beachfront",
}
MAX_QUOTE_NIGHTS = 27  # від 28 ночей діють місячні знижки, і ціна за ніч уже інша


def fix_name(value):
    for pattern, replacement in NAME_FIXES:
        value = re.sub(pattern, replacement, value)
    return value.strip()


def parse_bathrooms(text):
    if not isinstance(text, str):
        return None
    if "half" in text.lower():
        return 0.5
    match = re.match(r"([\d.]+)", text)
    return float(match.group(1)) if match else None


def build():
    raw = pd.read_csv(RAW, compression="gzip", low_memory=False)
    amenities = raw.amenities.fillna("[]").map(json.loads)
    checkin = pd.to_datetime(raw.price_quote_checkin_date, errors="coerce")
    checkout = pd.to_datetime(raw.price_quote_checkout_date, errors="coerce")
    license_text = raw.license.fillna("")

    df = pd.DataFrame({
        "price_eur": pd.to_numeric(raw.price.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce"),
        "host_group": pd.factorize(raw.host_id)[0],
        "room_type": raw.room_type.map(ROOM_TYPES),
        "property_type": raw.property_type,
        "neighbourhood": raw.neighbourhood_cleansed.map(fix_name),
        "municipality": raw.neighbourhood_group_cleansed.map(fix_name),
        "latitude": raw.latitude, "longitude": raw.longitude,
        "accommodates": raw.accommodates, "bedrooms": raw.bedrooms, "beds": raw.beds,
        "bathrooms": raw.bathrooms_text.map(parse_bathrooms),
        "shared_bath": raw.bathrooms_text.fillna("").str.contains("shared", case=False).astype(int),
        "minimum_nights": raw.minimum_nights,
        "host_years": raw.hosts_time_as_host_years,
        "host_listings": raw.calculated_host_listings_count,
        "is_superhost": (raw.host_is_superhost == "t").astype(int),
        "has_license": (~license_text.isin(["", "Exempt"])).astype(int),
        "number_of_reviews": raw.number_of_reviews,
        "review_scores_rating": raw.review_scores_rating,
        "review_scores_location": raw.review_scores_location,
        "review_scores_cleanliness": raw.review_scores_cleanliness,
        "amenities_count": amenities.map(len),
        "checkin_month": checkin.dt.month,
        "quote_nights": (checkout - checkin).dt.days,
    })
    for flag, pattern in AMENITIES.items():
        regex = re.compile(pattern, re.I)
        df[flag] = amenities.map(lambda items: int(any(regex.search(i) for i in items)))

    report = {"raw_rows": int(len(df)), "raw_columns": int(raw.shape[1]), "hosts": int(raw.host_id.nunique()),
              "max_host_listings": int(raw.host_id.value_counts().iloc[0]),
              "names_fixed": int((raw.neighbourhood_cleansed.map(fix_name) != raw.neighbourhood_cleansed).sum()),
              "unique_names_fixed": int(raw.neighbourhood_cleansed[raw.neighbourhood_cleansed.map(fix_name) != raw.neighbourhood_cleansed].nunique()),
              "empty_columns": int((raw.notna().sum() == 0).sum()),
              "raw_price_median": float(df.price_eur.median()), "raw_price_max": float(df.price_eur.max()),
              "missing_price_pct": float(df.price_eur.isna().mean() * 100),
              # Знак $ у колонці price не означає долари: валюту вказано в самому котируванні.
              "quote_currency": raw.price_quote_raw.dropna().map(lambda t: json.loads(t).get("quote", {}).get("currency")).value_counts(dropna=False).to_dict(),
              "missing_pct": {c: float(df[c].isna().mean() * 100) for c in
                              ("bedrooms", "beds", "bathrooms", "review_scores_rating", "checkin_month")}}

    def step(name, mask):
        nonlocal df
        before = len(df)
        df = df[mask(df)]
        report[name] = before - len(df)

    step("removed_no_price", lambda d: d.price_eur.notna())
    step("removed_price_out_of_range", lambda d: d.price_eur.between(20, 1000))
    step("removed_long_minimum_stay", lambda d: d.minimum_nights.fillna(1) <= 30)
    step("removed_long_quote", lambda d: d.quote_nights.isna() | (d.quote_nights <= MAX_QUOTE_NIGHTS))
    step("removed_no_room_type", lambda d: d.room_type.notna())
    report["final_rows"] = int(len(df))
    report["final_hosts"] = int(df.host_group.nunique())

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "listings_clean.csv", index=False, encoding="utf-8")
    (OUT / "cleaning_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return df, report


if __name__ == "__main__":
    clean, cleaning = build()
    print(json.dumps(cleaning, ensure_ascii=False, indent=1))
    print(clean.describe().T[["count", "mean", "50%", "min", "max"]].round(2).to_string())
