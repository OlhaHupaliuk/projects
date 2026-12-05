"""Universal CGM CSV parser, clinical AGP metrics, and lag/medical feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

MGDL_PER_MMOL = 18.0182

FEATURE_NAMES = [
    "glucose_now",
    "lag_15m",
    "lag_30m",
    "lag_45m",
    "lag_60m",
    "lag_90m",
    "lag_120m",
    "delta_15m",
    "delta_30m",
    "roc_15m",
    "accel_30m",
    "roll_mean_60m",
    "roll_std_60m",
    "roll_min_120m",
    "roll_max_120m",
    "hour_sin",
    "hour_cos",
    "medical_risk_index",
]


def parse_cgm_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Parse CGM exports from Yuwell Anytime, Glooko, Libre, Dexcom, or Shanghai clinical tables."""
    if df_raw is None or df_raw.empty:
        raise ValueError("Таблиця даних порожня.")

    cols_lower = {c: str(c).strip().lower() for c in df_raw.columns}

    ts_col = None
    for c, cl in cols_lower.items():
        if any(k in cl for k in ["timestamp", "datetime", "date", "time", "час", "дата"]):
            ts_col = c
            break
    if ts_col is None:
        ts_col = df_raw.columns[0]

    gl_col = None
    for c, cl in cols_lower.items():
        if c == ts_col:
            continue
        if any(k in cl for k in ["glucose_mmol", "cgm", "glucose", "глюкоз", "цукор", "historic glucose", "value"]):
            gl_col = c
            break
    if gl_col is None:
        num_cols = [c for c in df_raw.columns if c != ts_col and pd.api.types.is_numeric_dtype(df_raw[c])]
        if not num_cols:
            raise ValueError("Не знайдено числової колонки рівня глюкози.")
        gl_col = num_cols[0]

    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df_raw[ts_col], errors="coerce"),
        "raw_val": pd.to_numeric(
            df_raw[gl_col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        ),
    }).dropna(subset=["timestamp", "raw_val"])

    if out.empty:
        raise ValueError("Не вдалося розпізнати коректні записи дати/часу та рівня глюкози.")

    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    # Auto-detect mg/dL vs mmol/L: physiological median in mmol/L is ~4..16, in mg/dL is ~70..290
    col_hint = cols_lower[gl_col]
    if "mmol" in col_hint or "ммоль" in col_hint:
        is_mgdl = False
    elif "mg" in col_hint:
        is_mgdl = True
    else:
        is_mgdl = float(out["raw_val"].median()) > 32.0

    if is_mgdl:
        out["glucose_mgdl"] = out["raw_val"].round(1)
        out["glucose_mmol"] = (out["raw_val"] / MGDL_PER_MMOL).round(2)
    else:
        out["glucose_mmol"] = out["raw_val"].round(2)
        out["glucose_mgdl"] = (out["raw_val"] * MGDL_PER_MMOL).round(1)

    out = out[(out["glucose_mmol"] >= 1.5) & (out["glucose_mmol"] <= 33.3)].reset_index(drop=True)
    if len(out) < 3:
        raise ValueError("Замало валідних вимірювань глюкози в діапазоні 1.5–33.3 ммоль/л.")
    return out[["timestamp", "glucose_mmol", "glucose_mgdl"]]


def resample_to_15min_grid(df_clean: pd.DataFrame, max_gap_minutes: float = 35.0) -> pd.DataFrame:
    """Standardize 3-min (Yuwell Anytime), 5-min, or 15-min sensor streams onto 15-min steps per continuous segment."""
    df = df_clean.sort_values("timestamp").reset_index(drop=True).copy()
    dt_min = df["timestamp"].diff().dt.total_seconds().div(60.0).fillna(0.0)
    df["segment_id"] = (dt_min > max_gap_minutes).cumsum()

    segments = []
    for seg_id, grp in df.groupby("segment_id", sort=False):
        if len(grp) < 4:
            continue
        t_start = grp["timestamp"].iloc[0].ceil("15min")
        t_end = grp["timestamp"].iloc[-1].floor("15min")
        if t_end <= t_start:
            # Fallback if short window: align relative to last timestamp
            grid = pd.date_range(end=grp["timestamp"].iloc[-1], periods=max(1, int((grp["timestamp"].iloc[-1] - grp["timestamp"].iloc[0]).total_seconds() // 900) + 1), freq="15min")
        else:
            grid = pd.date_range(start=t_start, end=t_end, freq="15min")
        if len(grid) < 3:
            continue

        s = grp.set_index("timestamp")["glucose_mmol"]
        combined = s.reindex(s.index.union(grid)).sort_index().interpolate(method="time", limit=4)
        sampled = combined.reindex(grid).dropna()
        if len(sampled) >= 3:
            segments.append(pd.DataFrame({
                "timestamp": sampled.index,
                "glucose_mmol": sampled.values.round(2),
                "segment_id": int(seg_id),
            }))

    if not segments:
        return pd.DataFrame(columns=["timestamp", "glucose_mmol", "segment_id"])
    return pd.concat(segments, ignore_index=True)


def compute_medical_risk_index(
    glucose_now: np.ndarray,
    roc_15m: np.ndarray,
    roll_std_60m: np.ndarray,
    hours: np.ndarray,
) -> np.ndarray:
    """Composite clinical glycemic risk score (Syllabus Listing 8 adaptation for diabetes CGM)."""
    near_hypo = (glucose_now < 4.5).astype(float) * 2.5 + (glucose_now < 3.9).astype(float) * 2.0
    rapid_drop = (roc_15m < -0.04).astype(float) * 2.0
    high_spike = (glucose_now > 10.0).astype(float) * 1.5 + (roc_15m > 0.06).astype(float) * 1.0
    nocturnal = ((hours >= 0) & (hours < 6)).astype(float) * 1.0
    high_var = (roll_std_60m > 0.9).astype(float) * 1.0
    return (near_hypo + rapid_drop + high_spike + nocturnal + high_var).round(2)


def build_lag_features(grid_df: pd.DataFrame, include_targets: bool = False) -> pd.DataFrame:
    """Build 18 lag, velocity, volatility, circadian, and medical risk features per continuous segment."""
    parts = []
    for _, grp in grid_df.groupby("segment_id", sort=False):
        g = grp.sort_values("timestamp").copy()
        y = g["glucose_mmol"]

        g["glucose_now"] = y
        g["lag_15m"] = y.shift(1)
        g["lag_30m"] = y.shift(2)
        g["lag_45m"] = y.shift(3)
        g["lag_60m"] = y.shift(4)
        g["lag_90m"] = y.shift(6)
        g["lag_120m"] = y.shift(8)

        g["delta_15m"] = g["glucose_now"] - g["lag_15m"]
        g["delta_30m"] = g["glucose_now"] - g["lag_30m"]
        g["roc_15m"] = g["delta_15m"] / 15.0
        g["accel_30m"] = g["glucose_now"] - 2.0 * g["lag_15m"] + g["lag_30m"]

        g["roll_mean_60m"] = y.rolling(window=4, min_periods=4).mean()
        g["roll_std_60m"] = y.rolling(window=4, min_periods=4).std().fillna(0.0)
        g["roll_min_120m"] = y.rolling(window=8, min_periods=4).min()
        g["roll_max_120m"] = y.rolling(window=8, min_periods=4).max()

        hours = g["timestamp"].dt.hour + g["timestamp"].dt.minute / 60.0
        g["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        g["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        g["medical_risk_index"] = compute_medical_risk_index(
            g["glucose_now"].to_numpy(),
            g["roc_15m"].to_numpy(),
            g["roll_std_60m"].to_numpy(),
            hours.to_numpy(),
        )

        if include_targets:
            f1 = y.shift(-1)
            f2 = y.shift(-2)
            f3 = y.shift(-3)
            f4 = y.shift(-4)
            g["target_30m"] = f2
            g["target_60m"] = f4
            fut_mat = np.column_stack([f1, f2, f3, f4])
            valid_fut = ~np.isnan(fut_mat).any(axis=1)
            min_fut = np.min(np.nan_to_num(fut_mat, nan=999.0), axis=1)
            max_fut = np.max(np.nan_to_num(fut_mat, nan=-999.0), axis=1)
            g["target_hypo_60m"] = np.where(valid_fut, (min_fut < 3.9).astype(int), np.nan)
            g["target_hyper_60m"] = np.where(valid_fut, (max_fut > 10.0).astype(int), np.nan)

        req_cols = list(FEATURE_NAMES) + (["target_30m", "target_60m", "target_hypo_60m", "target_hyper_60m"] if include_targets else [])
        g = g.dropna(subset=req_cols)
        if not g.empty:
            parts.append(g)

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def compute_agp_metrics(df_clean: pd.DataFrame) -> dict:
    """Compute international consensus Ambulatory Glucose Profile (AGP) indicators."""
    vals = df_clean["glucose_mmol"].to_numpy(dtype=float)
    n = len(vals)
    mean_mmol = float(np.mean(vals))
    sd_mmol = float(np.std(vals))
    cv_pct = (sd_mmol / mean_mmol * 100.0) if mean_mmol > 0 else 0.0
    mean_mgdl = mean_mmol * MGDL_PER_MMOL
    gmi_pct = 3.31 + 0.02392 * mean_mgdl

    tbr_lvl2 = float(np.mean(vals < 3.0) * 100.0)
    tbr_lvl1 = float(np.mean((vals >= 3.0) & (vals < 3.9)) * 100.0)
    tir = float(np.mean((vals >= 3.9) & (vals <= 10.0)) * 100.0)
    tar_lvl1 = float(np.mean((vals > 10.0) & (vals <= 13.9)) * 100.0)
    tar_lvl2 = float(np.mean(vals > 13.9) * 100.0)

    df_hr = df_clean.assign(hour=df_clean["timestamp"].dt.hour)
    hourly = []
    for hr in range(24):
        sub = df_hr.loc[df_hr["hour"] == hr, "glucose_mmol"].to_numpy()
        if len(sub) > 0:
            hourly.append({
                "hour": hr,
                "p10": round(float(np.percentile(sub, 10)), 2),
                "p25": round(float(np.percentile(sub, 25)), 2),
                "p50": round(float(np.percentile(sub, 50)), 2),
                "p75": round(float(np.percentile(sub, 75)), 2),
                "p90": round(float(np.percentile(sub, 90)), 2),
            })

    span_days = max(0.1, (df_clean["timestamp"].max() - df_clean["timestamp"].min()).total_seconds() / 86400.0)
    return {
        "n_readings": int(n),
        "days_covered": round(span_days, 1),
        "latest_mmol": round(float(vals[-1]), 2),
        "mean_mmol": round(mean_mmol, 2),
        "sd_mmol": round(sd_mmol, 2),
        "cv_pct": round(cv_pct, 1),
        "gmi_pct": round(gmi_pct, 2),
        "tir_pct": round(tir, 1),
        "tbr_total_pct": round(tbr_lvl1 + tbr_lvl2, 1),
        "tbr_lvl1_pct": round(tbr_lvl1, 1),
        "tbr_lvl2_pct": round(tbr_lvl2, 1),
        "tar_total_pct": round(tar_lvl1 + tar_lvl2, 1),
        "tar_lvl1_pct": round(tar_lvl1, 1),
        "tar_lvl2_pct": round(tar_lvl2, 1),
        "hourly_agp": hourly,
    }


def generate_clinical_advice(
    glucose_now: float,
    pred_30m: float,
    pred_60m: float,
    hypo_prob: float,
    hyper_prob: float,
) -> dict:
    """Return structured clinical alert status and actionable Ukrainian guidance."""
    if glucose_now < 3.9 or pred_30m < 3.9 or hypo_prob >= 0.45:
        level = "hypo_alert"
        title = "Попередження про ризик гіпоглікемії"
        actions = [
            "Прогнозується зниження глюкози до небезпечної зони (< 3.9 ммоль/л) протягом найближчих 30–60 хвилин.",
            "Рекомендовано прийняти 12–15 г швидких вуглеводів (правило 15/15) та повторити контроль через 15 хвилин.",
            "Тимчасово утриматися від інтенсивного фізичного навантаження або керування авто.",
        ]
    elif glucose_now > 10.0 or pred_60m > 10.5 or hyper_prob >= 0.55:
        level = "hyper_alert"
        title = "Тенденція до гіперглікемії (> 10.0 ммоль/л)"
        actions = [
            "Очікується вихід або утримання рівня глюкози вище цільової межі 10.0 ммоль/л.",
            "Перевірте нещодавній прийом вуглеводів, водний баланс та актуальність базальної/болюсної схеми згідно з планом лікаря.",
            "Помірна прогулянка (15–20 хв) за відсутності кетонів допомагає плавно стабілізувати постпрандіальний пік.",
        ]
    else:
        level = "in_range"
        title = "Стабільна нормоглікемія (у цільовому коридорі)"
        actions = [
            "Поточний та прогнозований рівень глюкози перебуває у безпечному діапазоні 3.9–10.0 ммоль/л.",
            "Різких коливань швидкості зміни глюкози не зафіксовано — додаткові коригувальні дії не потрібні.",
        ]
    return {"level": level, "title": title, "actions": actions}


def clarke_zone_ab_share(y_true_mmol: np.ndarray, y_pred_mmol: np.ndarray) -> float:
    """Fraction of predictions falling in clinically accurate/benign Clarke Error Grid Zones A+B."""
    ref = y_true_mmol * MGDL_PER_MMOL
    pred = y_pred_mmol * MGDL_PER_MMOL
    rel_err = np.abs(pred - ref) / np.maximum(ref, 1.0)
    zone_a = (rel_err <= 0.20) | ((ref < 70.0) & (pred < 70.0))
    # Benign Zone B: outside 20% but does not trigger opposite dangerous clinical treatment
    dangerous = (
        ((ref >= 180.0) & (pred <= 70.0))
        | ((ref <= 70.0) & (pred >= 180.0))
        | ((ref >= 70.0) & (ref <= 180.0) & ((pred > 180.0) & (pred - ref > 110.0)))
        | ((ref < 70.0) & (pred > 70.0) & (pred <= 180.0))
        | ((ref > 240.0) & (pred >= 70.0) & (pred <= 180.0))
    )
    zone_ab = zone_a | (~dangerous)
    return float(np.mean(zone_ab))
