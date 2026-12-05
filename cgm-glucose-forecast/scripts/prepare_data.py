"""Prepare real ShanghaiT1DM & ShanghaiT2DM clinical CGM dataset and Yuwell-compatible sample CSVs."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.features import (
     build_lag_features,
    compute_agp_metrics,
    parse_cgm_dataframe,
    resample_to_15min_grid,
)

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
SAMPLE_DIR = os.path.join(OUT_DIR, "sample_patients")
os.makedirs(SAMPLE_DIR, exist_ok=True)


def main():
    files = []
    for ext in ("*.xlsx", "*.xls"):
        for p in glob.glob(os.path.join(RAW_DIR, "**", ext), recursive=True):
            bn = os.path.basename(p)
            if bn.startswith("~$") or "Summary" in bn:
                continue
            files.append(p)
    files = sorted(set(files))
    print(f"Found {len(files)} raw clinical CGM session files.")

    raw_traces = []
    feat_frames = []
    global_seg_offset = 0

    for fpath in files:
        bn = os.path.splitext(os.path.basename(fpath))[0]
        parts = bn.split("_")
        patient_id = parts[0]
        dtype = "T1DM" if "T1DM" in fpath else "T2DM"
        try:
            df_excel = pd.read_excel(fpath)
            clean = parse_cgm_dataframe(df_excel)
        except Exception as exc:
            print(f"  skipping {bn}: {exc}")
            continue

        clean["session_id"] = bn
        clean["patient_id"] = patient_id
        clean["diabetes_type"] = dtype
        raw_traces.append(clean)

        grid = resample_to_15min_grid(clean)
        if grid.empty:
            continue
        grid["segment_id"] = grid["segment_id"] + global_seg_offset
        global_seg_offset = int(grid["segment_id"].max()) + 1

        feats = build_lag_features(grid, include_targets=True)
        if feats.empty:
            continue
        feats["session_id"] = bn
        feats["patient_id"] = patient_id
        feats["diabetes_type"] = dtype
        feat_frames.append(feats)

    all_clean = pd.concat(raw_traces, ignore_index=True)
    all_feats = pd.concat(feat_frames, ignore_index=True)

    # Strict patient-level 80/20 split (no patient overlap between train and test)
    rng = np.random.default_rng(42)
    test_patients = set()
    for dtype in ["T1DM", "T2DM"]:
        pts = sorted(all_feats.loc[all_feats["diabetes_type"] == dtype, "patient_id"].unique())
        rng.shuffle(pts)
        n_test = max(2, int(round(len(pts) * 0.2)))
        test_patients.update(pts[:n_test])

    train_df = all_feats[~all_feats["patient_id"].isin(test_patients)].reset_index(drop=True)
    test_df = all_feats[all_feats["patient_id"].isin(test_patients)].reset_index(drop=True)

    all_clean.to_csv(os.path.join(OUT_DIR, "cgm_all_clean.csv"), index=False)
    train_df.to_csv(os.path.join(OUT_DIR, "train_features.csv"), index=False)
    test_df.to_csv(os.path.join(OUT_DIR, "test_features.csv"), index=False)

    # Create curated real sample CSVs from unseen test patients + a 3-min Yuwell Anytime format sample
    test_sessions = (
        all_clean[all_clean["patient_id"].isin(test_patients)]
        .groupby(["session_id", "diabetes_type", "patient_id"])
        .agg(
            n=("glucose_mmol", "count"),
            hypo_share=("glucose_mmol", lambda s: float((s < 3.9).mean())),
            hyper_share=("glucose_mmol", lambda s: float((s > 10.0).mean())),
            tir_share=("glucose_mmol", lambda s: float(((s >= 3.9) & (s <= 10.0)).mean())),
        )
        .reset_index()
    )
    test_sessions = test_sessions[test_sessions["n"] >= 350].copy()

    # Pick 4 distinct clinical profiles
    picked = []
    t1_sub = test_sessions[test_sessions["diabetes_type"] == "T1DM"].sort_values("hypo_share", ascending=False)
    if len(t1_sub) >= 1:
        picked.append((t1_sub.iloc[0]["session_id"], "Пацієнт ЦД 1 типу · Схильність до гіпоглікемій"))
    if len(t1_sub) >= 2:
        picked.append((t1_sub.iloc[-1]["session_id"], "Пацієнт ЦД 1 типу · Висока глікемічна варіабельність"))

    t2_sub = test_sessions[test_sessions["diabetes_type"] == "T2DM"].sort_values("tir_share", ascending=False)
    if len(t2_sub) >= 1:
        picked.append((t2_sub.iloc[0]["session_id"], "Пацієнт ЦД 2 типу · Компенсований профіль (TIR > 80%)"))
    if len(t2_sub) >= 2:
        picked.append((t2_sub.iloc[-1]["session_id"], "Пацієнт ЦД 2 типу · Виражені постпрандіальні піки"))

    manifest = []
    for idx, (sid, label) in enumerate(picked, 1):
        sub = all_clean[all_clean["session_id"] == sid][["timestamp", "glucose_mmol", "glucose_mgdl"]].copy()
        fname = f"patient_{sid}.csv"
        sub.to_csv(os.path.join(SAMPLE_DIR, fname), index=False)
        manifest.append({"id": sid, "label": label, "filename": fname, "rows": int(len(sub))})

        # For the first T1DM trace, also export a 3-minute Yuwell Anytime CT3 style CSV
        if idx == 1:
            s_3m = (
                sub.set_index("timestamp")["glucose_mmol"]
                .resample("3min")
                .interpolate(method="time", limit=5)
                .dropna()
            )
            yuwell_df = pd.DataFrame({
                "Timestamp": s_3m.index.strftime("%Y-%m-%d %H:%M:%S"),
                "Glucose (mmol/L)": s_3m.values.round(1),
                "Record Type": "CGM Sensor (3-min)",
            })
            yuwell_fname = "yuwell_anytime_sensor_3min.csv"
            yuwell_df.to_csv(os.path.join(SAMPLE_DIR, yuwell_fname), index=False)
            manifest.insert(0, {
                "id": "yuwell_3min",
                "label": "Формат Yuwell Anytime CT3 (крок 3 хв, ммоль/л)",
                "filename": yuwell_fname,
                "rows": int(len(yuwell_df)),
            })

    with open(os.path.join(SAMPLE_DIR, "sample_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    overall_agp = compute_agp_metrics(all_clean)
    eda_summary = {
        "n_sessions": int(all_clean["session_id"].nunique()),
        "n_patients": int(all_clean["patient_id"].nunique()),
        "n_t1dm_patients": int(all_clean.loc[all_clean["diabetes_type"] == "T1DM", "patient_id"].nunique()),
        "n_t2dm_patients": int(all_clean.loc[all_clean["diabetes_type"] == "T2DM", "patient_id"].nunique()),
        "n_raw_readings": int(len(all_clean)),
        "n_supervised_windows": int(len(all_feats)),
        "n_train_windows": int(len(train_df)),
        "n_test_windows": int(len(test_df)),
        "n_train_patients": int(train_df["patient_id"].nunique()),
        "n_test_patients": int(test_df["patient_id"].nunique()),
        "hypo_60m_rate": round(float(all_feats["target_hypo_60m"].mean()), 4),
        "hyper_60m_rate": round(float(all_feats["target_hyper_60m"].mean()), 4),
        "overall_agp": overall_agp,
    }
    with open(os.path.join(OUT_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    print("Data preparation complete!")
    print(json.dumps({k: v for k, v in eda_summary.items() if k != "overall_agp"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
