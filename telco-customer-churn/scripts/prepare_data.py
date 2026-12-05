"""
Data Preparation Script for Telco Customer Churn.
Course: Data Analysis Systems Design (Pavlyshenko B.M.)
Student: Hupaliuk Olha, FeI-46
"""

import os
import sys
import json
import pandas as pd
from sklearn.model_selection import train_test_split

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ml.features import engineer_features, clean_raw_data

def prepare():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    raw_path = os.path.join(base_dir, 'data', 'raw', 'Telco-Customer-Churn.csv')
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    os.makedirs(processed_dir, exist_ok=True)

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data not found at {raw_path}")

    print("Loading raw data from: Telco-Customer-Churn.csv")
    df = pd.read_csv(raw_path)
    print(f"Raw shape: {df.shape}")

    # Feature engineering
    q75_monthly = float(df['MonthlyCharges'].quantile(0.75))
    df_feat = engineer_features(df, monthly_charges_q75=q75_monthly)

    # Save cleaned full dataset
    clean_csv = os.path.join(processed_dir, 'cleaned_churn.csv')
    df_feat.to_csv(clean_csv, index=False)
    print(f"Cleaned dataset saved: {clean_csv} ({df_feat.shape})")

    # Split train/test (80/20 stratified by Churn)
    train_df, test_df = train_test_split(
        df_feat, test_size=0.20, random_state=42, stratify=df_feat['Churn']
    )
    train_df.to_csv(os.path.join(processed_dir, 'train.csv'), index=False)
    test_df.to_csv(os.path.join(processed_dir, 'test.csv'), index=False)
    print(f"Train set: {train_df.shape}, Test set: {test_df.shape}")

    # Compute EDA summary
    summary = {
        "total_records": len(df_feat),
        "total_features": len(df_feat.columns),
        "churn_rate": float(df_feat['Churn'].mean()),
        "retained_count": int((df_feat['Churn'] == 0).sum()),
        "churned_count": int((df_feat['Churn'] == 1).sum()),
        "avg_tenure_months": float(df_feat['tenure'].mean()),
        "median_tenure_months": float(df_feat['tenure'].median()),
        "avg_monthly_charges": float(df_feat['MonthlyCharges'].mean()),
        "monthly_charges_q75": q75_monthly,
        "avg_total_charges": float(df_feat['TotalCharges'].mean()),
        "contract_distribution": df_feat['Contract'].value_counts(normalize=True).to_dict(),
        "internet_distribution": df_feat['InternetService'].value_counts(normalize=True).to_dict(),
        "churn_by_contract": df_feat.groupby('Contract')['Churn'].mean().to_dict(),
        "churn_by_tech_support": df_feat.groupby('TechSupport')['Churn'].mean().to_dict(),
        "churn_by_internet": df_feat.groupby('InternetService')['Churn'].mean().to_dict()
    }

    summary_path = os.path.join(processed_dir, 'eda_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Summary metrics saved to: eda_summary.json")

if __name__ == '__main__':
    prepare()
