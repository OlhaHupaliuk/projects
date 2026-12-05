"""Generate calm clinical EDA figures for Shanghai CGM dataset."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.titlesize"] = 12.5
plt.rcParams["axes.titleweight"] = "bold"

SAGE = "#2E6F65"
SLATE = "#5C7385"
AMBER = "#C07D45"
ROSE = "#B84A54"


def main():
    clean = pd.read_csv(os.path.join(DATA_DIR, "cgm_all_clean.csv"), parse_dates=["timestamp"])
    train_f = pd.read_csv(os.path.join(DATA_DIR, "train_features.csv"))
    with open(os.path.join(DATA_DIR, "eda_summary.json"), "r", encoding="utf-8") as f:
        eda = json.load(f)

    # 1. Glucose distribution with clinical thresholds
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    vals = clean["glucose_mmol"].clip(upper=24.0)
    ax.axvspan(1.5, 3.9, color=ROSE, alpha=0.12, label="Гіпоглікемія (< 3.9 ммоль/л)")
    ax.axvspan(3.9, 10.0, color=SAGE, alpha=0.12, label="Цільовий коридор TIR (3.9–10.0)")
    ax.axvspan(10.0, 24.5, color=AMBER, alpha=0.10, label="Гіперглікемія (> 10.0 ммоль/л)")
    sns.histplot(vals, bins=55, kde=True, color=SLATE, edgecolor="white", ax=ax)
    ax.axvline(3.9, color=ROSE, linestyle="--", linewidth=1.6)
    ax.axvline(10.0, color=AMBER, linestyle="--", linewidth=1.6)
    ax.set_xlim(2.0, 24.0)
    ax.set_title("Розподіл вимірювань глюкози CGM-сенсорів за клінічними зонами")
    ax.set_xlabel("Рівень глюкози, ммоль/л")
    ax.set_ylabel("Кількість вимірювань")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "glucose_distribution.png"))
    plt.close()

    # 2. Ambulatory Glucose Profile (24h modal day)
    agp_hr = pd.DataFrame(eda["overall_agp"]["hourly_agp"])
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.fill_between(agp_hr["hour"], agp_hr["p10"], agp_hr["p90"], color=SLATE, alpha=0.16, label="10–90% перцентилі")
    ax.fill_between(agp_hr["hour"], agp_hr["p25"], agp_hr["p75"], color=SAGE, alpha=0.28, label="25–75% інтерквартильний розмах")
    ax.plot(agp_hr["hour"], agp_hr["p50"], color=SAGE, linewidth=2.5, label="Медіана (50%)")
    ax.axhline(3.9, color=ROSE, linestyle="--", linewidth=1.3, label="Межа гіпоглікемії (3.9)")
    ax.axhline(10.0, color=AMBER, linestyle="--", linewidth=1.3, label="Межа гіперглікемії (10.0)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_title("Добовий амбулаторний глікемічний профіль (AGP, 24 години)")
    ax.set_xlabel("Година доби")
    ax.set_ylabel("Глюкоза, ммоль/л")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "agp_modal_day.png"))
    plt.close()

    # 3. TIR / TBR / TAR comparison between T1DM and T2DM
    rows_t = []
    for dt, grp in clean.groupby("diabetes_type"):
        g = grp["glucose_mmol"].to_numpy()
        rows_t.append({
            "Тип діабету": "ЦД 1 типу (T1DM)" if dt == "T1DM" else "ЦД 2 типу (T2DM)",
            "Гіпоглікемія (<3.9)": float(np.mean(g < 3.9) * 100),
            "У нормі TIR (3.9–10.0)": float(np.mean((g >= 3.9) & (g <= 10.0)) * 100),
            "Гіперглікемія (>10.0)": float(np.mean(g > 10.0) * 100),
        })
    tdf = pd.DataFrame(rows_t).set_index("Тип діабету")
    ax = tdf.plot(kind="barh", stacked=True, figsize=(8.8, 3.8), color=[ROSE, SAGE, AMBER], width=0.55)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", label_type="center", color="white", fontweight="bold", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_title("Структура часу в глікемічних діапазонах (TBR / TIR / TAR)")
    ax.set_xlabel("Частка часу моніторингу, %")
    ax.set_ylabel("")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tir_by_diabetes_type.png"))
    plt.close()

    # 4. Sample multi-day sensor trace
    top_sid = clean.groupby("session_id").size().idxmax()
    sub = clean[clean["session_id"] == top_sid].head(380)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.axhspan(3.9, 10.0, color=SAGE, alpha=0.10, label="Цільова зона 3.9–10.0 ммоль/л")
    ax.plot(sub["timestamp"], sub["glucose_mmol"], color=SLATE, linewidth=1.8, label="Сигнал CGM-сенсора")
    hypo_pts = sub[sub["glucose_mmol"] < 3.9]
    if not hypo_pts.empty:
        ax.scatter(hypo_pts["timestamp"], hypo_pts["glucose_mmol"], color=ROSE, s=26, zorder=4, label="Епізоди < 3.9 ммоль/л")
    ax.axhline(3.9, color=ROSE, linestyle="--", linewidth=1.1)
    ax.axhline(10.0, color=AMBER, linestyle="--", linewidth=1.1)
    ax.set_title(f"Приклад безперервного моніторингу глюкози (сесія {top_sid})")
    ax.set_xlabel("Дата і час")
    ax.set_ylabel("Глюкоза, ммоль/л")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "sample_patient_trace.png"))
    plt.close()

    # 5. Rate of change distribution
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    roc = train_f["roc_15m"].clip(-0.22, 0.22)
    sns.histplot(roc, bins=50, kde=True, color=SAGE, ax=ax)
    ax.axvline(-0.06, color=ROSE, linestyle="--", label="Швидке падіння (-0.06 ммоль/л/хв)")
    ax.axvline(0.06, color=AMBER, linestyle="--", label="Швидке зростання (+0.06 ммоль/л/хв)")
    ax.set_title("Розподіл швидкості зміни рівня глюкози (Rate of Change)")
    ax.set_xlabel("Швидкість зміни, ммоль/л за хвилину")
    ax.set_ylabel("Кількість вікон")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roc_velocity_distribution.png"))
    plt.close()

    # 6. Correlation heatmap
    corr_cols = [
        "glucose_now", "lag_15m", "lag_30m", "lag_60m", "delta_15m",
        "accel_30m", "roll_mean_60m", "roll_std_60m", "medical_risk_index",
        "target_30m", "target_60m",
    ]
    corr = train_f[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax, annot_kws={"size": 8})
    ax.set_title("Матриця кореляцій лагових та медичних ознак із прогнозом (+30 / +60 хв)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_correlation.png"))
    plt.close()

    print("EDA figures saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
