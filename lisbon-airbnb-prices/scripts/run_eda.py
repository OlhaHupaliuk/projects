"""Розвідувальний аналіз очищених даних. Результат: рисунки і reports/metrics/eda_summary.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT))
from chart_style import ACCENT, DIV_CMAP, INK2, MUTED, SEQ_CMAP, apply_style, plt
from ml.features import engineer_features

FIG = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"

AMENITY_LABELS = {
    "has_pool": "Басейн", "has_hot_tub": "Гаряча ванна", "has_gym": "Спортзал", "is_waterfront": "Біля води",
    "has_sea_view": "Вид на море", "has_river_view": "Вид на річку", "has_ac": "Кондиціонер", "has_elevator": "Ліфт",
    "has_dishwasher": "Посудомийна машина", "has_washer": "Пральна машина", "has_parking": "Паркування",
    "has_balcony": "Балкон або патіо", "has_workspace": "Робоче місце",
}


def fig_price(df):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    axes[0].hist(df.price_eur, bins=60, color=ACCENT, edgecolor="white", linewidth=0.5)
    axes[0].axvline(df.price_eur.median(), color=INK2, linewidth=1.2)
    axes[0].set_title("Ціна за ніч", loc="left")
    axes[0].set_xlabel("євро")
    axes[1].hist(np.log1p(df.price_eur), bins=50, color=ACCENT, edgecolor="white", linewidth=0.5)
    axes[1].set_title("Логарифм ціни", loc="left")
    axes[1].set_xlabel("log(1 + ціна)")
    axes[0].set_ylabel("Кількість оголошень")
    fig.savefig(FIG / "price_distribution.png")
    plt.close(fig)


def fig_room_type(df):
    order = df.groupby("room_type").price_eur.median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8, 3.2))
    data = [df[df.room_type == r].price_eur for r in order]
    box = ax.boxplot(data, vert=False, tick_labels=list(order), showfliers=False, widths=0.55, patch_artist=True,
                     medianprops={"color": "white", "linewidth": 1.6}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for patch in box["boxes"]:
        patch.set(facecolor=ACCENT, edgecolor=ACCENT)
    ax.invert_yaxis()
    ax.set_xlabel("Ціна за ніч, євро (без викидів)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "price_by_room_type.png")
    plt.close(fig)


def fig_neighbourhoods(df, top=15):
    table = df.groupby("neighbourhood").price_eur.agg(["count", "median"])
    table = table[table["count"] >= 100].sort_values("median", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.barh(table.index, table["median"], color=ACCENT, height=0.65)
    for i, (value, n) in enumerate(zip(table["median"], table["count"])):
        ax.annotate(f"{value:.0f} ({n})", (value, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Медіанна ціна за ніч, євро (у дужках кількість оголошень)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "price_by_neighbourhood.png")
    plt.close(fig)


def fig_map(df):
    part = df[df.distance_center_km < 45]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    sc = ax.scatter(part.longitude, part.latitude, c=np.log1p(part.price_eur), cmap=SEQ_CMAP, s=4, alpha=0.75, linewidth=0,
                    vmin=np.log1p(part.price_eur.quantile(0.05)), vmax=np.log1p(part.price_eur.quantile(0.95)))
    ax.scatter([-9.1364], [38.7075], marker="x", color="#e34948", s=70, zorder=5)
    ax.annotate("центр Лісабона", (-9.1364, 38.7075), xytext=(8, -12), textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xlabel("Довгота")
    ax.set_ylabel("Широта")
    bar = fig.colorbar(sc, ax=ax, fraction=0.04)
    ticks = [50, 100, 150, 250, 400]
    bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
    bar.set_label("Ціна за ніч, євро")
    fig.savefig(FIG / "price_map.png")
    plt.close(fig)


def fig_guests(df):
    part = df[df.accommodates <= 10]
    groups = sorted(part.accommodates.unique())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    box = ax.boxplot([part[part.accommodates == g].price_eur for g in groups], tick_labels=[int(g) for g in groups],
                     showfliers=False, widths=0.6, patch_artist=True, medianprops={"color": "white", "linewidth": 1.6},
                     whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for patch in box["boxes"]:
        patch.set(facecolor=ACCENT, edgecolor=ACCENT)
    ax.set_xlabel("Кількість гостей")
    ax.set_ylabel("Ціна за ніч, євро")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "price_by_guests.png")
    plt.close(fig)


def fig_corr(df, columns, labels):
    corr = df[columns].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.4, 6))
    im = ax.imshow(corr, cmap=DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(value) > 0.6 else "#0b0b0b")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.savefig(FIG / "correlation.png")
    plt.close(fig)
    return corr


def iqr_outliers(series):
    q1, q3 = series.quantile([0.25, 0.75])
    span = q3 - q1
    return float(((series < q1 - 1.5 * span) | (series > q3 + 1.5 * span)).mean() * 100)


def main():
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/processed/listings_clean.csv")
    df["distance_center_km"] = engineer_features(df)["distance_center_km"]
    fig_price(df)
    fig_room_type(df)
    fig_neighbourhoods(df)
    fig_map(df)
    fig_guests(df)

    numeric = ["price_eur", "accommodates", "bedrooms", "beds", "bathrooms", "distance_center_km", "host_listings",
               "number_of_reviews", "review_scores_rating", "amenities_count"]
    labels = ["Ціна", "Гостей", "Спалень", "Ліжок", "Ванних", "До центру", "Оголошень хоста", "Відгуків", "Рейтинг", "Зручностей"]
    corr = fig_corr(df, numeric, labels)

    def kruskal(column, min_size=30):
        groups = [g.price_eur.values for _, g in df.groupby(column) if len(g) >= min_size]
        result = stats.kruskal(*groups)
        return {"H": float(result.statistic), "p": float(result.pvalue), "groups": len(groups)}

    amenity_rows = []
    for flag, label in AMENITY_LABELS.items():
        yes, no = df[df[flag] == 1].price_eur, df[df[flag] == 0].price_eur
        test = stats.mannwhitneyu(yes, no)
        amenity_rows.append({"feature": label, "share_pct": float(df[flag].mean() * 100), "median_yes": float(yes.median()),
                             "median_no": float(no.median()), "p": float(test.pvalue)})
    amenity_rows.sort(key=lambda r: r["median_yes"] - r["median_no"], reverse=True)

    def group_table(column, top=None, min_size=1):
        table = df.groupby(column).price_eur.agg(["count", "median"]).reset_index()
        table = table[table["count"] >= min_size].sort_values("median", ascending=False)
        table = table.head(top) if top else table
        return [{"name": row[column], "n": int(row["count"]), "median": float(row["median"])} for _, row in table.iterrows()]

    months = df.dropna(subset=["checkin_month"]).groupby("checkin_month").price_eur.agg(["count", "median"])
    summary = {
        "rows": int(len(df)), "hosts": int(df.host_group.nunique()), "neighbourhoods": int(df.neighbourhood.nunique()),
        "municipalities": int(df.municipality.nunique()),
        "price": {k: float(v) for k, v in df.price_eur.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).items()},
        "price_skew": float(df.price_eur.skew()), "log_price_skew": float(np.log1p(df.price_eur).skew()),
        "outliers_iqr_pct": {c: iqr_outliers(df[c].dropna()) for c in ("price_eur", "accommodates", "bedrooms", "number_of_reviews", "amenities_count")},
        "missing_pct": {c: float(df[c].isna().mean() * 100) for c in ("bedrooms", "beds", "bathrooms", "review_scores_rating", "review_scores_location", "checkin_month")},
        "room_types": group_table("room_type"), "municipality": group_table("municipality", min_size=100),
        "neighbourhood_top": group_table("neighbourhood", top=10, min_size=100),
        "kruskal": {c: kruskal(c) for c in ("room_type", "municipality", "neighbourhood", "property_type")},
        "spearman_price": {label: float(corr.loc[col, "price_eur"]) for col, label in zip(numeric, labels) if col != "price_eur"},
        "strong_pairs": [{"a": labels[i], "b": labels[j], "r": float(corr.iloc[i, j])} for i in range(len(labels)) for j in range(i + 1, len(labels)) if abs(corr.iloc[i, j]) >= 0.6],
        "amenities": amenity_rows,
        "checkin_months": [{"month": int(m), "n": int(v["count"]), "median": float(v["median"])} for m, v in months.iterrows()],
        "checkin_autumn_share_pct": float(df.checkin_month.isin([9, 10]).mean() * 100),
        "superhost": {"share_pct": float(df.is_superhost.mean() * 100), "median_yes": float(df[df.is_superhost == 1].price_eur.median()),
                      "median_no": float(df[df.is_superhost == 0].price_eur.median())},
    }
    (METRICS / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "price", "price_skew", "log_price_skew", "kruskal", "spearman_price", "strong_pairs", "room_types")}, ensure_ascii=False, indent=0))
    print(pd.DataFrame(amenity_rows).round(1).to_string())
    print("Рисунки:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
