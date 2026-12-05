"""
Model Training, Hyperparameter Tuning, SMOTE Balancing, and Comparison for Telco Customer Churn.
Course: Data Analysis Systems Design (Pavlyshenko B.M.)
Student: Hupaliuk Olha, FeI-46
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, accuracy_score,
    roc_curve, precision_recall_curve, confusion_matrix,
    brier_score_loss
)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

import lightgbm as lgb
import xgboost as xgb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ml.features import CATEGORICAL_COLS, NUMERICAL_COLS


def smote_oversample(X: np.ndarray, y: np.ndarray, k_neighbors: int = 5, random_state: int = 42):
    """Synthetic Minority Over-sampling Technique (SMOTE) on continuous/encoded feature matrix."""
    rng = np.random.default_rng(random_state)
    X_min = X[y == 1]
    n_maj = int(np.sum(y == 0))
    n_min = len(X_min)
    n_syn = n_maj - n_min
    if n_syn <= 0 or n_min <= 1:
        return X, y

    k = min(k_neighbors, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1)
    nn.fit(X_min)
    neighbors = nn.kneighbors(X_min, return_distance=False)[:, 1:]

    base_idx = rng.integers(0, n_min, size=n_syn)
    nbr_pos = rng.integers(0, k, size=n_syn)
    nbr_idx = neighbors[base_idx, nbr_pos]
    gaps = rng.random((n_syn, 1))
    X_syn = X_min[base_idx] + gaps * (X_min[nbr_idx] - X_min[base_idx])

    X_res = np.vstack([X, X_syn])
    y_res = np.concatenate([y, np.ones(n_syn, dtype=y.dtype)])
    return X_res, y_res


def train_and_evaluate():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    train_path = os.path.join(base_dir, 'data', 'processed', 'train.csv')
    test_path = os.path.join(base_dir, 'data', 'processed', 'test.csv')
    eda_path = os.path.join(base_dir, 'data', 'processed', 'eda_summary.json')
    models_dir = os.path.join(base_dir, 'models')
    fig_dir = os.path.join(base_dir, 'reports', 'figures')
    metrics_dir = os.path.join(base_dir, 'reports', 'metrics')

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    with open(eda_path, 'r', encoding='utf-8') as f:
        eda_summary = json.load(f)

    cat_cols = [c for c in CATEGORICAL_COLS if c in train_df.columns]
    num_cols = [c for c in NUMERICAL_COLS if c in train_df.columns]
    feature_cols = cat_cols + num_cols

    X_train = train_df[feature_cols]
    y_train = train_df['Churn'].values
    X_test = test_df[feature_cols]
    y_test = test_df['Churn'].values

    print(f"Features: {len(feature_cols)} ({len(cat_cols)} cat, {len(num_cols)} num)", flush=True)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}", flush=True)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    preprocessor.fit(X_train)
    X_train_proc = preprocessor.transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    encoded_cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols)
    all_feature_names = num_cols + list(encoded_cat_names)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n--- Hyperparameter Tuning (RandomizedSearchCV, 5-Fold StratifiedKFold) ---", flush=True)
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=1),
        param_distributions={
            'n_estimators': [100, 150, 200],
            'max_depth': [6, 8, 10, 12],
            'min_samples_split': [4, 6, 10],
            'min_samples_leaf': [2, 4]
        },
        n_iter=8, scoring='roc_auc', cv=cv, random_state=42, n_jobs=1
    )
    rf_search.fit(X_train_proc, y_train)

    lgb_search = RandomizedSearchCV(
        lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=1),
        param_distributions={
            'n_estimators': [100, 150, 200],
            'learning_rate': [0.03, 0.05, 0.08],
            'num_leaves': [15, 23, 31],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        },
        n_iter=8, scoring='roc_auc', cv=cv, random_state=42, n_jobs=1
    )
    lgb_search.fit(X_train_proc, y_train)

    xgb_search = RandomizedSearchCV(
        xgb.XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=1),
        param_distributions={
            'n_estimators': [120, 150, 200],
            'learning_rate': [0.03, 0.05, 0.08],
            'max_depth': [3, 4, 5],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9]
        },
        n_iter=8, scoring='roc_auc', cv=cv, random_state=42, n_jobs=1
    )
    xgb_search.fit(X_train_proc, y_train)

    best_params = {
        'Random Forest': rf_search.best_params_,
        'LightGBM': lgb_search.best_params_,
        'XGBoost': xgb_search.best_params_,
    }
    for m_name, p_dict in best_params.items():
        print(f"  Best {m_name}: {p_dict}", flush=True)

    models = {
        'Baseline (Dummy)': DummyClassifier(strategy='most_frequent'),
        'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
        'Random Forest': rf_search.best_estimator_,
        'LightGBM': lgb_search.best_estimator_,
        'XGBoost': xgb_search.best_estimator_,
    }

    cv_results = {}
    print("\n--- 5-Fold Cross Validation ---", flush=True)
    for name, model in models.items():
        roc_scores, pr_scores = [], []
        for train_idx, val_idx in cv.split(X_train_proc, y_train):
            m = model.__class__(**model.get_params())
            m.fit(X_train_proc[train_idx], y_train[train_idx])
            if name != 'Baseline (Dummy)' and hasattr(m, 'predict_proba'):
                preds = m.predict_proba(X_train_proc[val_idx])[:, 1]
                roc_scores.append(roc_auc_score(y_train[val_idx], preds))
                pr_scores.append(average_precision_score(y_train[val_idx], preds))
            else:
                roc_scores.append(0.5)
                pr_scores.append(float(np.mean(y_train[val_idx])))

        cv_results[name] = {
            'cv_roc_auc_mean': float(np.mean(roc_scores)),
            'cv_roc_auc_std': float(np.std(roc_scores)),
            'cv_pr_auc_mean': float(np.mean(pr_scores))
        }
        print(f"{name:22s} | ROC-AUC: {np.mean(roc_scores):.4f} (+/- {np.std(roc_scores):.4f}) | PR-AUC: {np.mean(pr_scores):.4f}", flush=True)

    # SMOTE CV check (Week 11 requirement: SMOTE for imbalanced datasets)
    smote_rocs, smote_prs = [], []
    for train_idx, val_idx in cv.split(X_train_proc, y_train):
        X_tr_sm, y_tr_sm = smote_oversample(X_train_proc[train_idx], y_train[train_idx], random_state=42)
        m_sm = xgb.XGBClassifier(**xgb_search.best_params_, random_state=42, eval_metric='logloss', n_jobs=1)
        m_sm.fit(X_tr_sm, y_tr_sm)
        preds_sm = m_sm.predict_proba(X_train_proc[val_idx])[:, 1]
        smote_rocs.append(roc_auc_score(y_train[val_idx], preds_sm))
        smote_prs.append(average_precision_score(y_train[val_idx], preds_sm))
    cv_results['XGBoost + SMOTE'] = {
        'cv_roc_auc_mean': float(np.mean(smote_rocs)),
        'cv_roc_auc_std': float(np.std(smote_rocs)),
        'cv_pr_auc_mean': float(np.mean(smote_prs))
    }

    # Weighted Soft Voting Ensemble (RF + LightGBM + XGBoost) based on CV excess ROC-AUC
    w_rf = max(0.01, cv_results['Random Forest']['cv_roc_auc_mean'] - 0.5)
    w_lgb = max(0.01, cv_results['LightGBM']['cv_roc_auc_mean'] - 0.5)
    w_xgb = max(0.01, cv_results['XGBoost']['cv_roc_auc_mean'] - 0.5)
    ensemble = VotingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(**rf_search.best_params_, random_state=42, n_jobs=1)),
            ('lgb', lgb.LGBMClassifier(**lgb_search.best_params_, random_state=42, verbose=-1, n_jobs=1)),
            ('xgb', xgb.XGBClassifier(**xgb_search.best_params_, random_state=42, eval_metric='logloss', n_jobs=1))
        ],
        voting='soft',
        weights=[round(w_rf, 4), round(w_lgb, 4), round(w_xgb, 4)]
    )
    ens_rocs, ens_prs = [], []
    for train_idx, val_idx in cv.split(X_train_proc, y_train):
        m_e = VotingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(**rf_search.best_params_, random_state=42, n_jobs=1)),
                ('lgb', lgb.LGBMClassifier(**lgb_search.best_params_, random_state=42, verbose=-1, n_jobs=1)),
                ('xgb', xgb.XGBClassifier(**xgb_search.best_params_, random_state=42, eval_metric='logloss', n_jobs=1))
            ],
            voting='soft',
            weights=[round(w_rf, 4), round(w_lgb, 4), round(w_xgb, 4)]
        )
        m_e.fit(X_train_proc[train_idx], y_train[train_idx])
        preds_e = m_e.predict_proba(X_train_proc[val_idx])[:, 1]
        ens_rocs.append(roc_auc_score(y_train[val_idx], preds_e))
        ens_prs.append(average_precision_score(y_train[val_idx], preds_e))
    cv_results['Ensemble (RF+LGB+XGB)'] = {
        'cv_roc_auc_mean': float(np.mean(ens_rocs)),
        'cv_roc_auc_std': float(np.std(ens_rocs)),
        'cv_pr_auc_mean': float(np.mean(ens_prs))
    }
    models['Ensemble (RF+LGB+XGB)'] = ensemble

    # Evaluate all models on Test set
    test_eval = {}
    test_probas = {}

    print("\n--- Test Set Evaluation ---", flush=True)
    for name, model in models.items():
        model.fit(X_train_proc, y_train)
        if name != 'Baseline (Dummy)' and hasattr(model, 'predict_proba'):
            probas = model.predict_proba(X_test_proc)[:, 1]
        else:
            probas = np.zeros(len(y_test))

        test_probas[name] = probas
        preds = (probas >= 0.5).astype(int)

        roc = roc_auc_score(y_test, probas) if name != 'Baseline (Dummy)' else 0.5
        pr = average_precision_score(y_test, probas) if name != 'Baseline (Dummy)' else float(np.mean(y_test))
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        acc = accuracy_score(y_test, preds)
        brier = brier_score_loss(y_test, probas)

        test_eval[name] = {
            'roc_auc': float(roc),
            'pr_auc': float(pr),
            'f1_score': float(f1),
            'precision': float(prec),
            'recall': float(rec),
            'accuracy': float(acc),
            'brier_score': float(brier)
        }
        print(f"{name:25s} | ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f} | F1: {f1:.4f} | Recall: {rec:.4f} | Acc: {acc:.4f}", flush=True)

    # Also fit & evaluate XGBoost + SMOTE on full train -> test
    X_tr_sm_full, y_tr_sm_full = smote_oversample(X_train_proc, y_train, random_state=42)
    xgb_smote = xgb.XGBClassifier(**xgb_search.best_params_, random_state=42, eval_metric='logloss', n_jobs=1)
    xgb_smote.fit(X_tr_sm_full, y_tr_sm_full)
    probas_smote = xgb_smote.predict_proba(X_test_proc)[:, 1]
    preds_smote = (probas_smote >= 0.5).astype(int)
    test_probas['XGBoost + SMOTE'] = probas_smote
    test_eval['XGBoost + SMOTE'] = {
        'roc_auc': float(roc_auc_score(y_test, probas_smote)),
        'pr_auc': float(average_precision_score(y_test, probas_smote)),
        'f1_score': float(f1_score(y_test, preds_smote, zero_division=0)),
        'precision': float(precision_score(y_test, preds_smote, zero_division=0)),
        'recall': float(recall_score(y_test, preds_smote, zero_division=0)),
        'accuracy': float(accuracy_score(y_test, preds_smote)),
        'brier_score': float(brier_score_loss(y_test, probas_smote))
    }
    print(f"{'XGBoost + SMOTE':25s} | ROC-AUC: {test_eval['XGBoost + SMOTE']['roc_auc']:.4f} | "
          f"F1(0.5): {test_eval['XGBoost + SMOTE']['f1_score']:.4f} | Recall(0.5): {test_eval['XGBoost + SMOTE']['recall']:.4f}", flush=True)

    # Select champion by CV ROC-AUC among deployable pipelines (no test-set peeking!)
    deployable = ['Logistic Regression', 'Random Forest', 'LightGBM', 'XGBoost', 'Ensemble (RF+LGB+XGB)']
    champion_name = max(deployable, key=lambda k: cv_results[k]['cv_roc_auc_mean'])
    champion_model = models[champion_name]
    print(f"\nChampion model (by 5-fold CV): {champion_name} (CV ROC-AUC = {cv_results[champion_name]['cv_roc_auc_mean']:.4f}, Test ROC-AUC = {test_eval[champion_name]['roc_auc']:.4f})", flush=True)

    # Optimal threshold tuning on Out-Of-Fold CV predictions of champion (leak-free!)
    oof_probas = np.zeros(len(y_train))
    for train_idx, val_idx in cv.split(X_train_proc, y_train):
        if champion_name == 'Ensemble (RF+LGB+XGB)':
            m_oof = VotingClassifier(
                estimators=[
                    ('rf', RandomForestClassifier(**rf_search.best_params_, random_state=42, n_jobs=1)),
                    ('lgb', lgb.LGBMClassifier(**lgb_search.best_params_, random_state=42, verbose=-1, n_jobs=1)),
                    ('xgb', xgb.XGBClassifier(**xgb_search.best_params_, random_state=42, eval_metric='logloss', n_jobs=1))
                ],
                voting='soft',
                weights=[round(w_rf, 4), round(w_lgb, 4), round(w_xgb, 4)]
            )
        else:
            m_oof = champion_model.__class__(**champion_model.get_params())
        m_oof.fit(X_train_proc[train_idx], y_train[train_idx])
        oof_probas[val_idx] = m_oof.predict_proba(X_train_proc[val_idx])[:, 1]

    thresholds = np.linspace(0.15, 0.85, 71)
    oof_f1 = [f1_score(y_train, (oof_probas >= t).astype(int)) for t in thresholds]
    optimal_threshold = round(float(thresholds[int(np.argmax(oof_f1))]), 2)

    champ_probas = test_probas[champion_name]
    opt_preds_test = (champ_probas >= optimal_threshold).astype(int)
    def_preds_test = (champ_probas >= 0.5).astype(int)
    optimal_metrics = {
        'threshold': optimal_threshold,
        'f1_score': float(f1_score(y_test, opt_preds_test)),
        'precision': float(precision_score(y_test, opt_preds_test)),
        'recall': float(recall_score(y_test, opt_preds_test)),
        'accuracy': float(accuracy_score(y_test, opt_preds_test)),
        'extra_saved_customers': int(np.sum((opt_preds_test == 1) & (y_test == 1)) - np.sum((def_preds_test == 1) & (y_test == 1)))
    }
    print(f"Optimal threshold (CV): {optimal_threshold:.2f} -> Test F1 = {optimal_metrics['f1_score']:.4f}, Recall = {optimal_metrics['recall']:.4f}", flush=True)

    # Plot 1: ROC Curves
    fig, ax = plt.subplots(figsize=(7.2, 5.5), dpi=300)
    for name, probas in test_probas.items():
        if name == 'Baseline (Dummy)':
            continue
        fpr, tpr, _ = roc_curve(y_test, probas)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {test_eval[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1.4, alpha=0.7, label='Random (AUC = 0.500)')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=11)
    ax.set_title('Порівняння ROC-кривих на тестовій вибірці', fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc='lower right', frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'roc_curves.png'))
    plt.close()

    # Plot 2: PR Curves
    fig, ax = plt.subplots(figsize=(7.2, 5.5), dpi=300)
    for name, probas in test_probas.items():
        if name == 'Baseline (Dummy)':
            continue
        prec_c, rec_c, _ = precision_recall_curve(y_test, probas)
        ax.plot(rec_c, prec_c, lw=2, label=f"{name} (PR-AUC = {test_eval[name]['pr_auc']:.3f})")
    ax.set_xlabel('Recall', fontsize=11)
    ax.set_ylabel('Precision', fontsize=11)
    ax.set_title('Precision-Recall криві моделей відтоку', fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc='upper right', frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'pr_curves.png'))
    plt.close()

    # Plot 3: Confusion Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    cm_default = confusion_matrix(y_test, def_preds_test)
    cm_opt = confusion_matrix(y_test, opt_preds_test)

    sns.heatmap(cm_default, annot=True, fmt='d', cmap='Blues', ax=ax1, cbar=False,
                xticklabels=['Залишився (0)', 'Відтік (1)'], yticklabels=['Залишився (0)', 'Відтік (1)'])
    ax1.set_title(f"{champion_name}: Поріг 0.50", fontsize=11, fontweight='bold')
    ax1.set_ylabel('Справжній клас', fontsize=10)
    ax1.set_xlabel('Передбачений клас', fontsize=10)

    sns.heatmap(cm_opt, annot=True, fmt='d', cmap='Greens', ax=ax2, cbar=False,
                xticklabels=['Залишився (0)', 'Відтік (1)'], yticklabels=['Залишився (0)', 'Відтік (1)'])
    ax2.set_title(f"{champion_name}: Оптимальний поріг {optimal_threshold:.2f}", fontsize=11, fontweight='bold')
    ax2.set_ylabel('Справжній клас', fontsize=10)
    ax2.set_xlabel('Передбачений клас', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'confusion_matrix.png'))
    plt.close()

    # Plot 4: Feature Importance (LightGBM)
    lgb_model = models['LightGBM']
    importances = lgb_model.feature_importances_
    feat_df = pd.DataFrame({'feature': all_feature_names, 'importance': [int(x) for x in importances]})
    feat_df = feat_df.sort_values('importance', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8.2, 6), dpi=300)
    ax.barh(feat_df['feature'][::-1], feat_df['importance'][::-1], color='#2563EB', edgecolor='#1E3A8A', linewidth=0.5)
    ax.set_xlabel('Важливість ознаки (Split Importance)', fontsize=11)
    ax.set_title('Топ-15 найбільш впливових ознак для прогнозу відтоку', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'feature_importance.png'))
    plt.close()

    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', champion_model)
    ])

    model_save_path = os.path.join(models_dir, 'churn_model.joblib')
    joblib.dump(full_pipeline, model_save_path)
    print(f"Full pipeline saved to {model_save_path}", flush=True)

    algo_map = {
        'Ensemble (RF+LGB+XGB)': 'Soft VotingClassifier (Random Forest + LightGBM + XGBoost)',
        'XGBoost': 'XGBClassifier (Gradient Boosted Trees)',
        'LightGBM': 'LGBMClassifier (Leaf-wise Gradient Boosting)',
        'Random Forest': 'RandomForestClassifier (Bagging Trees)',
        'Logistic Regression': 'LogisticRegression (L2 Regularized)',
    }

    metadata = {
        'model_name': champion_name,
        'algorithm': algo_map.get(champion_name, champion_name),
        'target': 'Churn',
        'optimal_threshold': optimal_threshold,
        'default_threshold': 0.5,
        'monthly_charges_q75': float(eda_summary.get('monthly_charges_q75', 89.85)),
        'optimal_threshold_metrics': optimal_metrics,
        'best_params': best_params,
        'metrics_test': test_eval[champion_name],
        'all_models_eval': test_eval,
        'cv_results': cv_results,
        'categorical_columns': cat_cols,
        'numerical_columns': num_cols,
        'feature_names': feature_cols,
        'top_features': feat_df.to_dict(orient='records'),
        'allowed_values': {
            col: [int(x) if isinstance(x, (np.integer, int)) else str(x)
                  for x in sorted(list(train_df[col].dropna().unique()))]
            for col in cat_cols
        }
    }

    meta_path = os.path.join(models_dir, 'metadata.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    metrics_save_path = os.path.join(metrics_dir, 'model_comparison.json')
    with open(metrics_save_path, 'w', encoding='utf-8') as f:
        json.dump(test_eval, f, indent=2, ensure_ascii=False)

    print("Training and evaluation completed successfully!", flush=True)


if __name__ == '__main__':
    train_and_evaluate()
