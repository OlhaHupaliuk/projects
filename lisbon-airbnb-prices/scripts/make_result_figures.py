"""Рисунки результатів моделей: порівняння, прогноз проти факту, важливість ознак."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from chart_style import ACCENT, INK2, MUTED, apply_style, plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"

FEATURE_LABELS = {
    "accommodates": "Кількість гостей", "bedrooms": "Спальні", "beds": "Ліжка", "bathrooms": "Ванні кімнати",
    "minimum_nights": "Мінімум ночей", "latitude": "Широта", "longitude": "Довгота", "distance_center_km": "Відстань до центру",
    "host_years": "Стаж хоста", "host_listings": "Оголошень у хоста", "number_of_reviews": "Кількість відгуків",
    "review_scores_rating": "Рейтинг", "review_scores_location": "Оцінка розташування", "review_scores_cleanliness": "Оцінка чистоти",
    "amenities_count": "Кількість зручностей", "checkin_month": "Місяць заїзду", "quote_nights": "Ночей у котируванні",
    "beds_per_guest": "Ліжок на гостя", "bedrooms_per_guest": "Спалень на гостя", "baths_per_guest": "Ванних на гостя",
    "is_superhost": "Суперхост", "shared_bath": "Спільна ванна", "has_license": "Є ліцензія", "has_ac": "Кондиціонер",
    "has_pool": "Басейн", "has_dishwasher": "Посудомийна машина", "has_washer": "Пральна машина", "has_elevator": "Ліфт",
    "has_parking": "Паркування", "has_balcony": "Балкон", "has_workspace": "Робоче місце", "has_hot_tub": "Гаряча ванна",
    "has_gym": "Спортзал", "has_sea_view": "Вид на море", "has_river_view": "Вид на річку", "is_waterfront": "Біля води",
    "room_type": "Тип житла", "property_type": "Вид об'єкта", "neighbourhood": "Район", "municipality": "Муніципалітет",
}


def fig_models(report):
    errors = pd.Series({k: v["MAPE"] for k, v in report["test"].items()}).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    colors = [ACCENT if name == report["best_model"] else "#b7d3f6" for name in errors.index]
    ax.barh(errors.index, errors.values, color=colors, height=0.65)
    for i, value in enumerate(errors.values):
        ax.annotate(f"{value:.1f}%".replace(".", ","), (value, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.set_xlabel("MAPE на тестовій вибірці, %")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)


def fig_pred_vs_actual():
    test = pd.read_csv(METRICS / "test_predictions.csv")
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([20, 1000], [20, 1000], color=MUTED, linewidth=1)
    ax.scatter(test.actual, test.predicted, s=6, color=ACCENT, alpha=0.3, linewidth=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [25, 50, 100, 200, 400, 800]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(20, 1000)
    ax.set_ylim(20, 1000)
    ax.set_xlabel("Фактична ціна, євро")
    ax.set_ylabel("Прогноз, євро")
    fig.savefig(FIG / "pred_vs_actual.png")
    plt.close(fig)


def fig_errors():
    test = pd.read_csv(METRICS / "test_predictions.csv")
    pct = (test.predicted - test.actual) / test.actual * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(pct.clip(-100, 150), bins=60, color=ACCENT, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=INK2, linewidth=1.2)
    ax.set_xlabel("Похибка прогнозу, % (завищення праворуч від нуля)")
    ax.set_ylabel("Кількість оголошень")
    fig.savefig(FIG / "error_distribution.png")
    plt.close(fig)


def fig_importance():
    importance = pd.read_csv(METRICS / "permutation_importance.csv").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.barh(importance.feature.map(lambda f: FEATURE_LABELS.get(f, f)), importance.importance, xerr=importance["std"],
            color=ACCENT, height=0.65, error_kw={"ecolor": MUTED, "linewidth": 1})
    ax.set_xlabel("Зростання MAE в лог-масштабі після перемішування ознаки")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "feature_importance.png")
    plt.close(fig)


def main():
    apply_style()
    report = json.loads((METRICS / "model_metrics.json").read_text(encoding="utf-8"))
    fig_models(report)
    fig_pred_vs_actual()
    fig_errors()
    fig_importance()
    print("Готово:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
