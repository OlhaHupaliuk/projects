"""Навчання і порівняння моделей прогнозування ціни за алгоритмом Проєкту 1.

Завантаження, інженерія ознак, розбиття, масштабування, Random Forest, XGBoost, LightGBM,
ансамбль XGBoost + LightGBM, оцінка, важливість ознак і збереження для API.

Оголошення одного хоста не потрапляють одночасно в навчальну і тестову вибірки:
один хост часто ставить схожі ціни на схожі квартири, і без цього якість була б завищена.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.features import BINARY, CATEGORICAL, FEATURES, LEAKAGE_FIELDS, NUMERIC, model_frame  # noqa: E402

warnings.filterwarnings("ignore", message="X does not have valid feature names")
SEED = 42


def preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="не вказано")),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("bin", "passthrough", BINARY), ("cat", categorical, CATEGORICAL)])


def pipe(model) -> Pipeline:
    return Pipeline([("prep", preprocessor()), ("model", model)])


SEARCH_SPACES = {
    "Random Forest": (
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"model__n_estimators": [200, 300], "model__max_depth": [15, 20, 30, None],
         "model__min_samples_split": [2, 5, 10], "model__min_samples_leaf": [1, 2, 4],
         "model__max_features": ["sqrt", 0.3, 0.5]}, 10,
    ),
    "XGBoost": (
        xgb.XGBRegressor(random_state=SEED, n_jobs=-1, objective="reg:squarederror"),
        {"model__n_estimators": [400, 700, 1000], "model__max_depth": [4, 6, 8],
         "model__learning_rate": [0.02, 0.03, 0.05, 0.08], "model__subsample": [0.7, 0.8, 1.0],
         "model__colsample_bytree": [0.5, 0.7, 0.9], "model__min_child_weight": [1, 3, 5, 10],
         "model__reg_lambda": [1, 3, 10]}, 20,
    ),
    "LightGBM": (
        lgb.LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
        {"model__n_estimators": [400, 700, 1000], "model__num_leaves": [15, 31, 63, 127],
         "model__learning_rate": [0.02, 0.03, 0.05, 0.08], "model__subsample": [0.7, 0.8, 1.0],
         "model__subsample_freq": [1], "model__colsample_bytree": [0.5, 0.7, 0.9],
         "model__min_child_samples": [5, 10, 20, 40], "model__reg_lambda": [0, 1, 5]}, 20,
    ),
}


def metrics(y_log_true, y_log_pred) -> dict:
    true, pred = np.expm1(y_log_true), np.expm1(y_log_pred)
    pct = np.abs(pred - true) / true
    return {
        "MAE": float(mean_absolute_error(true, pred)), "RMSE": float(root_mean_squared_error(true, pred)),
        "MAPE": float(mean_absolute_percentage_error(true, pred) * 100), "MedAPE": float(np.median(pct) * 100),
        "R2": float(r2_score(true, pred)), "R2_log": float(r2_score(y_log_true, y_log_pred)),
        "within_10": float((pct <= 0.10).mean() * 100), "within_20": float((pct <= 0.20).mean() * 100),
    }


def neighbourhood_baseline(train, test) -> np.ndarray:
    """Бейзлайн: медіанна ціна в районі для того самого типу житла, інакше медіана типу."""
    by_both = train.groupby(["neighbourhood", "room_type"]).price_eur.median()
    by_type = train.groupby("room_type").price_eur.median()
    keys = pd.MultiIndex.from_frame(test[["neighbourhood", "room_type"]])
    pred = pd.Series(by_both.reindex(keys).to_numpy(), index=test.index).fillna(test.room_type.map(by_type)).fillna(train.price_eur.median())
    return np.log1p(pred.to_numpy())


def main():
    df = pd.read_csv(ROOT / "data/processed/listings_clean.csv")
    X, y, groups = model_frame(df), np.log1p(df.price_eur), df.host_group
    assert list(X.columns) == FEATURES and not set(X.columns) & LEAKAGE_FIELDS

    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
    g_tr = groups.iloc[train_idx]
    assert not set(g_tr) & set(groups.iloc[test_idx])
    print(f"Навчання: {len(X_tr)}, тест: {len(X_te)}, хостів: {groups.nunique()}", flush=True)
    cv = GroupKFold(n_splits=5)

    test, cv_scores, train_scores, params, fitted, oof, seconds = {}, {}, {}, {}, {}, {}, {}
    baseline_name = "Бейзлайн (медіана району і типу)"
    test[baseline_name] = metrics(y_te, neighbourhood_baseline(df.iloc[train_idx], df.iloc[test_idx]))

    start = time.time()
    ridge = pipe(Ridge(alpha=3.0))
    oof["Ridge"] = cross_val_predict(ridge, X_tr, y_tr, cv=cv, groups=g_tr)
    fitted["Ridge"] = ridge.fit(X_tr, y_tr)
    test["Ridge"] = metrics(y_te, ridge.predict(X_te))
    seconds["Ridge"] = time.time() - start

    for name, (model, space, n_iter) in SEARCH_SPACES.items():
        start = time.time()
        search = RandomizedSearchCV(pipe(model), space, n_iter=n_iter, cv=cv, random_state=SEED,
                                    scoring="neg_mean_absolute_error", refit=True, n_jobs=1)
        search.fit(X_tr, y_tr, groups=g_tr)
        fitted[name] = search.best_estimator_
        params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        oof[name] = cross_val_predict(search.best_estimator_, X_tr, y_tr, cv=cv, groups=g_tr)
        test[name] = metrics(y_te, search.best_estimator_.predict(X_te))
        seconds[name] = time.time() - start
        print(name, round(seconds[name]), "с", {k: round(test[name][k], 3) for k in ("MAPE", "MedAPE", "R2", "R2_log")}, params[name], flush=True)

    for name in ("Ridge", *SEARCH_SPACES):
        cv_scores[name] = metrics(y_tr, oof[name])
        train_scores[name] = metrics(y_tr, fitted[name].predict(X_tr))

    # Ансамбль методички: ваги обернено пропорційні похибці на крос-валідації.
    mae = {n: mean_absolute_error(np.expm1(y_tr), np.expm1(oof[n])) for n in ("XGBoost", "LightGBM")}
    weights = [1 / mae["XGBoost"], 1 / mae["LightGBM"]]
    weights = [w / sum(weights) for w in weights]
    ensemble = "Ансамбль XGBoost + LightGBM"
    oof[ensemble] = weights[0] * oof["XGBoost"] + weights[1] * oof["LightGBM"]
    cv_scores[ensemble] = metrics(y_tr, oof[ensemble])
    ensemble_test = weights[0] * fitted["XGBoost"].predict(X_te) + weights[1] * fitted["LightGBM"].predict(X_te)
    test[ensemble] = metrics(y_te, ensemble_test)
    train_scores[ensemble] = metrics(y_tr, weights[0] * fitted["XGBoost"].predict(X_tr) + weights[1] * fitted["LightGBM"].predict(X_tr))

    # Найкращу модель обираємо за крос-валідацією, тест лише підтверджує результат.
    best = min(cv_scores, key=lambda n: cv_scores[n]["MAE"])
    best_pred = ensemble_test if best == ensemble else fitted[best].predict(X_te)
    print("Найкраща за крос-валідацією:", best, flush=True)

    # Наскільки завищила б якість перевірка без розділення за хостами.
    random_cv = cross_val_predict(fitted["LightGBM"], X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=SEED))
    leak = {"random_kfold": metrics(y_tr, random_cv), "group_kfold": cv_scores["LightGBM"]}

    # Діапазон ціни: реальні залишки крос-валідації (5-й і 95-й процентилі в лог-масштабі).
    residuals = y_tr.to_numpy() - oof[best]
    low_q, high_q = np.quantile(residuals, [0.05, 0.95])
    y_te_arr = y_te.to_numpy()
    coverage = float(((y_te_arr >= best_pred + low_q) & (y_te_arr <= best_pred + high_q)).mean() * 100)

    def segment(mask, label):
        return {"segment": label, "n": int(mask.sum()), **metrics(y_te[mask], best_pred[mask.to_numpy()])} if mask.sum() >= 30 else None

    segments = [segment(X_te.room_type == r, r) for r in X_te.room_type.value_counts().index]
    segments += [segment(X_te.municipality == "Lisboa", "місто Лісабон"), segment(X_te.municipality != "Lisboa", "передмістя")]
    prices = np.expm1(y_te)
    segments += [segment(prices < 100, "дешевше 100 євро"), segment((prices >= 100) & (prices < 250), "100-250 євро"), segment(prices >= 250, "від 250 євро")]

    importance_model = fitted["LightGBM"] if best == ensemble else fitted[best]
    perm = permutation_importance(importance_model, X_te, y_te, n_repeats=8, random_state=SEED, n_jobs=1,
                                  scoring="neg_mean_absolute_error")
    importance = pd.DataFrame({"feature": X_te.columns, "importance": perm.importances_mean, "std": perm.importances_std}).sort_values("importance", ascending=False)

    if best == ensemble:
        final = VotingRegressor([("xgb", fitted["XGBoost"]), ("lgbm", fitted["LightGBM"])], weights=weights)
    else:
        final = fitted[best]
    final.fit(X, y)

    models_dir, metrics_dir = ROOT / "models", ROOT / "reports" / "metrics"
    models_dir.mkdir(exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, models_dir / "price_model.joblib", compress=3)

    locations = df.groupby("neighbourhood").agg(latitude=("latitude", "median"), longitude=("longitude", "median"),
                                                municipality=("municipality", "first"), n=("price_eur", "size"))
    meta = {
        "model_name": best, "trained_on_rows": int(len(X)), "currency": "EUR", "snapshot": "2026-09-19",
        "interval_log": {"low": float(low_q), "high": float(high_q), "nominal_pct": 90, "test_coverage_pct": coverage},
        "test_metrics": test[best], "ensemble_weights": {"xgboost": weights[0], "lightgbm": weights[1]},
        "neighbourhoods": {k: {"latitude": float(v.latitude), "longitude": float(v.longitude), "municipality": v.municipality, "n": int(v.n)}
                           for k, v in locations.iterrows()},
        "room_types": df.room_type.value_counts().index.tolist(),
        "property_types": df.property_type.value_counts().head(25).index.tolist(),
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    report = {"test": test, "cv": cv_scores, "train": train_scores, "best_params": params, "best_model": best,
              "fit_seconds": seconds, "segments": [s for s in segments if s], "interval": meta["interval_log"],
              "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)), "n_groups": int(groups.nunique()),
              "n_features_input": len(FEATURES), "leakage_check": leak, "ensemble_weights": meta["ensemble_weights"],
              "search_iterations": {k: v[2] for k, v in SEARCH_SPACES.items()}}
    (metrics_dir / "model_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    importance.to_csv(metrics_dir / "permutation_importance.csv", index=False)
    pd.DataFrame({"actual": np.expm1(y_te_arr), "predicted": np.expm1(best_pred), "room_type": X_te.room_type.to_numpy()}).to_csv(metrics_dir / "test_predictions.csv", index=False)

    print(pd.DataFrame(test).T[["MAE", "MAPE", "MedAPE", "R2", "R2_log", "within_20"]].round(2).to_string())
    print("CV:", pd.DataFrame(cv_scores).T[["MAE", "MAPE", "R2_log"]].round(2).to_string())
    print("Train R2_log:", {k: round(v["R2_log"], 3) for k, v in train_scores.items()})
    print("Витік (LightGBM): випадкове розбиття", round(leak["random_kfold"]["MAPE"], 1), "проти розбиття за хостами", round(leak["group_kfold"]["MAPE"], 1))
    print("Покриття 90% діапазону:", round(coverage, 1), "| межі log:", round(low_q, 3), round(high_q, 3))
    print(importance.head(12).round(4).to_string(index=False))
    print(pd.DataFrame(report["segments"])[["segment", "n", "MAPE", "MedAPE", "R2_log"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
