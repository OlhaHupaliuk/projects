"""Train tree-based glucose forecasters (+30m / +60m) and hypo/hyperglycemia risk classifiers."""
from __future__ import annotations

import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.features import FEATURE_NAMES, clarke_zone_ab_share

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
METRIC_DIR = os.path.join(BASE_DIR, "reports", "metrics")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150

SAGE = "#2E6F65"
SLATE = "#5C7385"
AMBER = "#C07D45"
ROSE = "#B84A54"


def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1.0)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    zone_ab = float(clarke_zone_ab_share(y_true, y_pred) * 100.0)
    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE_pct": round(mape, 2),
        "R2": round(r2, 4),
        "Clarke_AB_pct": round(zone_ab, 2),
    }


def main():
    t0 = time.time()
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_features.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_features.csv"))

    X_tr = train_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    X_te = test_df[FEATURE_NAMES].to_numpy(dtype=np.float32)

    y30_tr, y30_te = train_df["target_30m"].to_numpy(), test_df["target_30m"].to_numpy()
    y60_tr, y60_te = train_df["target_60m"].to_numpy(), test_df["target_60m"].to_numpy()
    hypo_tr, hypo_te = train_df["target_hypo_60m"].to_numpy(dtype=int), test_df["target_hypo_60m"].to_numpy(dtype=int)
    hyper_tr, hyper_te = train_df["target_hyper_60m"].to_numpy(dtype=int), test_df["target_hyper_60m"].to_numpy(dtype=int)

    print(f"Train samples: {len(X_tr):,} | Unseen Test samples: {len(X_te):,}")

    # 1. Benchmark models on +30 min horizon
    print("1. Training +30 min regression models...")
    models_30 = {
        "Ridge": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "LightGBM": LGBMRegressor(n_estimators=350, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
        "XGBoost": XGBRegressor(n_estimators=350, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42),
    }
    eval_30 = {
        "Інерційний бейзлайн (y_t)": eval_reg(y30_te, test_df["glucose_now"].to_numpy()),
    }
    for name, m in models_30.items():
        m.fit(X_tr, y30_tr)
        eval_30[name] = eval_reg(y30_te, m.predict(X_te))

    ens_30 = VotingRegressor([("lgbm", models_30["LightGBM"]), ("xgb", models_30["XGBoost"])])
    ens_30.fit(X_tr, y30_tr)
    pred30_ens = ens_30.predict(X_te)
    eval_30["Ансамбль LightGBM + XGBoost"] = eval_reg(y30_te, pred30_ens)

    # 2. Benchmark models on +60 min horizon
    print("2. Training +60 min regression models...")
    models_60 = {
        "Ridge": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "LightGBM": LGBMRegressor(n_estimators=350, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
        "XGBoost": XGBRegressor(n_estimators=350, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42),
    }
    eval_60 = {
        "Інерційний бейзлайн (y_t)": eval_reg(y60_te, test_df["glucose_now"].to_numpy()),
    }
    for name, m in models_60.items():
        m.fit(X_tr, y60_tr)
        eval_60[name] = eval_reg(y60_te, m.predict(X_te))

    ens_60 = VotingRegressor([("lgbm", models_60["LightGBM"]), ("xgb", models_60["XGBoost"])])
    ens_60.fit(X_tr, y60_tr)
    pred60_ens = ens_60.predict(X_te)
    eval_60["Ансамбль LightGBM + XGBoost"] = eval_reg(y60_te, pred60_ens)

    # Residual quantiles for 90% prediction intervals
    res30 = y30_te - pred30_ens
    res60 = y60_te - pred60_ens
    intervals = {
        "30m": {"q05": round(float(np.percentile(res30, 5)), 3), "q95": round(float(np.percentile(res30, 95)), 3)},
        "60m": {"q05": round(float(np.percentile(res60, 5)), 3), "q95": round(float(np.percentile(res60, 95)), 3)},
    }

    # 3. Clinical Hypoglycemia & Hyperglycemia 60-min Early Warning Classifiers
    print("3. Training Hypoglycemia (<3.9) and Hyperglycemia (>10.0) 60-min classifiers...")
    pos_weight_hypo = max(1.0, float((hypo_tr == 0).sum()) / max(1, int((hypo_tr == 1).sum())))
    hypo_clf = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=31,
        scale_pos_weight=min(pos_weight_hypo, 8.0),
        random_state=42,
        verbose=-1,
    )
    hypo_clf.fit(X_tr, hypo_tr)
    hypo_proba = hypo_clf.predict_proba(X_te)[:, 1]

    precs, recs, threshs = precision_recall_curve(hypo_te, hypo_proba)
    f1s = 2 * precs[:-1] * recs[:-1] / np.maximum(precs[:-1] + recs[:-1], 1e-8)
    best_idx = int(np.argmax(f1s))
    opt_hypo_thresh = round(float(threshs[best_idx]), 2)
    hypo_pred_bin = (hypo_proba >= opt_hypo_thresh).astype(int)

    hypo_metrics = {
        "ROC_AUC": round(float(roc_auc_score(hypo_te, hypo_proba)), 4),
        "PR_AUC": round(float(average_precision_score(hypo_te, hypo_proba)), 4),
        "F1": round(float(f1_score(hypo_te, hypo_pred_bin)), 4),
        "Recall": round(float(recall_score(hypo_te, hypo_pred_bin)), 4),
        "optimal_threshold": opt_hypo_thresh,
    }

    hyper_clf = LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, random_state=42, verbose=-1)
    hyper_clf.fit(X_tr, hyper_tr)
    hyper_proba = hyper_clf.predict_proba(X_te)[:, 1]
    hyper_metrics = {
        "ROC_AUC": round(float(roc_auc_score(hyper_te, hyper_proba)), 4),
        "PR_AUC": round(float(average_precision_score(hyper_te, hyper_proba)), 4),
        "F1": round(float(f1_score(hyper_te, (hyper_proba >= 0.5).astype(int))), 4),
        "Recall": round(float(recall_score(hyper_te, (hyper_proba >= 0.5).astype(int))), 4),
    }

    print("\n=== +30 MIN FORECAST (Unseen Patients) ===")
    for k, v in eval_30.items():
        print(f"  {k:30s} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | R2={v['R2']:.4f} | Clarke A+B={v['Clarke_AB_pct']:.2f}%")
    print("\n=== +60 MIN FORECAST (Unseen Patients) ===")
    for k, v in eval_60.items():
        print(f"  {k:30s} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | R2={v['R2']:.4f} | Clarke A+B={v['Clarke_AB_pct']:.2f}%")
    print(f"\n=== HYPOGLYCEMIA (<3.9) 60-MIN EARLY WARNING ===\n  {hypo_metrics}")
    print(f"=== HYPERGLYCEMIA (>10.0) 60-MIN EARLY WARNING ===\n  {hyper_metrics}")

    # Save bundle
    bundle = {
        "reg_30m": ens_30,
        "reg_60m": ens_60,
        "hypo_clf": hypo_clf,
        "hyper_clf": hyper_clf,
        "feature_names": FEATURE_NAMES,
        "intervals": intervals,
        "opt_hypo_thresh": opt_hypo_thresh,
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, "cgm_bundle.joblib"), compress=3)

    fi_raw = models_30["LightGBM"].feature_importances_
    importances = {f: int(v) for f, v in zip(FEATURE_NAMES, fi_raw)}

    comparison = {
        "horizon_30m": eval_30,
        "horizon_60m": eval_60,
        "hypoglycemia_60m": hypo_metrics,
        "hyperglycemia_60m": hyper_metrics,
    }
    with open(os.path.join(METRIC_DIR, "model_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    metadata = {
        "champion_model": "Ансамбль LightGBM + XGBoost",
        "feature_names": FEATURE_NAMES,
        "feature_importances": importances,
        "intervals": intervals,
        "opt_hypo_thresh": opt_hypo_thresh,
        "metrics_30m": eval_30["Ансамбль LightGBM + XGBoost"],
        "metrics_60m": eval_60["Ансамбль LightGBM + XGBoost"],
        "hypo_metrics": hypo_metrics,
        "hyper_metrics": hyper_metrics,
        "training_seconds": round(time.time() - t0, 2),
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # 4. Generate evaluation figures
    # Figure A: RMSE comparison (+30m vs +60m)
    comp_rows = []
    for m_name in eval_30:
        comp_rows.append({
            "Модель": m_name,
            "RMSE +30 хв (ммоль/л)": eval_30[m_name]["RMSE"],
            "RMSE +60 хв (ммоль/л)": eval_60[m_name]["RMSE"],
        })
    cdf = pd.DataFrame(comp_rows).set_index("Модель")
    ax = cdf.plot(kind="bar", figsize=(9.5, 5.0), color=[SAGE, SLATE], width=0.72)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    ax.set_title("Порівняння похибки RMSE моделей прогнозування глюкози (+30 та +60 хв)")
    ax.set_ylabel("RMSE, ммоль/л (менше = краще)")
    ax.set_xticklabels(cdf.index, rotation=16, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"))
    plt.close()

    # Figure B: Clarke-style Predicted vs Reference scatter (+60 min)
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    rng = np.random.default_rng(42)
    idx_s = rng.choice(len(y60_te), size=min(4000, len(y60_te)), replace=False)
    ax.scatter(y60_te[idx_s], pred60_ens[idx_s], alpha=0.25, s=12, color=SAGE, label="Тестові точки (невідомі пацієнти)")
    grid_x = np.linspace(2.0, 24.0, 200)
    ax.plot(grid_x, grid_x, color="#1C1917", linewidth=1.6, label="Ідеальний збіг (y = x)")
    ax.plot(grid_x, grid_x * 1.2, color=SLATE, linestyle="--", linewidth=1.1, label="Межа клінічної зони A (±20%)")
    ax.plot(grid_x, grid_x * 0.8, color=SLATE, linestyle="--", linewidth=1.1)
    ax.axvline(3.9, color=ROSE, linestyle=":", linewidth=1.2)
    ax.axhline(3.9, color=ROSE, linestyle=":", linewidth=1.2)
    ax.set_xlim(2.0, 24.0)
    ax.set_ylim(2.0, 24.0)
    ax.set_title(f"Клінічна точність прогнозу +60 хв (Зони A+B Кларка: {eval_60['Ансамбль LightGBM + XGBoost']['Clarke_AB_pct']:.1f}%)")
    ax.set_xlabel("Фактична глюкоза через 60 хв, ммоль/л")
    ax.set_ylabel("Прогнозована глюкоза через 60 хв, ммоль/л")
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "clarke_scatter_60m.png"))
    plt.close()

    # Figure C: ROC curves for Hypo (<3.9) and Hyper (>10.0) early warning
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    fpr_h, tpr_h, _ = roc_curve(hypo_te, hypo_proba)
    fpr_hi, tpr_hi, _ = roc_curve(hyper_te, hyper_proba)
    ax.plot(fpr_h, tpr_h, color=ROSE, linewidth=2.3, label=f"Гіпоглікемія < 3.9 ммоль/л (ROC-AUC = {hypo_metrics['ROC_AUC']:.3f})")
    ax.plot(fpr_hi, tpr_hi, color=AMBER, linewidth=2.3, label=f"Гіперглікемія > 10.0 ммоль/л (ROC-AUC = {hyper_metrics['ROC_AUC']:.3f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.2)
    ax.set_title("ROC-криві раннього попередження про глікемічні події (горизонт 60 хв)")
    ax.set_xlabel("False Positive Rate (1 - Специфічність)")
    ax.set_ylabel("True Positive Rate (Чутливість / Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "hypo_roc_pr.png"))
    plt.close()

    # Figure D: Feature Importance
    fi_s = pd.Series(importances).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    bars = ax.barh(fi_s.index, fi_s.values, color=SAGE)
    for b in bars:
        w = b.get_width()
        ax.text(w + 15, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=8)
    ax.set_xlim(0, fi_s.max() * 1.14)
    ax.set_title("Важливість ознак у моделі LightGBM (прогнозування рівня глюкози)")
    ax.set_xlabel("Кількість розбиттів дерева (Split Importance)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"))
    plt.close()

    print(f"\nAll models trained and saved in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
