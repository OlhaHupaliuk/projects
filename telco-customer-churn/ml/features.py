"""
Customer Churn Feature Engineering and Business Logic.
Course: Data Analysis Systems Design (Pavlyshenko B.M.)
Student: Hupaliuk Olha, FeI-46
"""

import numpy as np
import pandas as pd

# Core columns expected by the model
CATEGORICAL_COLS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod', 'tenure_group'
]

NUMERICAL_COLS = [
    'tenure', 'MonthlyCharges', 'TotalCharges', 'tenure_years',
    'num_services', 'charge_per_service', 'total_to_monthly_ratio',
    'is_month_to_month', 'has_tech_support', 'has_online_security',
    'has_fiber_optic', 'high_monthly_charges', 'paperless_and_echeck'
]

SERVICE_COLS = [
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies'
]


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans raw Telco Churn DataFrame."""
    data = df.copy()

    # Clean TotalCharges (spaces converted to NaN, then filled)
    if 'TotalCharges' in data.columns:
        data['TotalCharges'] = pd.to_numeric(data['TotalCharges'].astype(str).str.strip(), errors='coerce')
        # Where TotalCharges is NaN (tenure == 0), estimate as MonthlyCharges * tenure
        data['TotalCharges'] = data['TotalCharges'].fillna(data['MonthlyCharges'] * data['tenure'])
        data['TotalCharges'] = data['TotalCharges'].fillna(0.0)

    # Encode target if present
    if 'Churn' in data.columns:
        if data['Churn'].dtype == object or str(data['Churn'].dtype).startswith('str'):
            data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0, '1': 1, '0': 0}).fillna(0).astype(int)

    return data


def engineer_features(df: pd.DataFrame, monthly_charges_q75: float = 89.85) -> pd.DataFrame:
    """Performs domain feature engineering for churn analysis."""
    data = clean_raw_data(df)

    # Tenure in years
    data['tenure_years'] = (data['tenure'] / 12.0).round(2)

    # Tenure groups
    data['tenure_group'] = pd.cut(
        data['tenure'],
        bins=[-1, 12, 24, 48, 60, 100],
        labels=['0-12m', '13-24m', '25-48m', '49-60m', '60m+']
    ).astype(str)

    # Number of active digital services
    service_count = np.zeros(len(data), dtype=int)
    for col in SERVICE_COLS:
        if col in data.columns:
            service_count += (data[col] == 'Yes').astype(int)
    data['num_services'] = service_count

    # Charge per service ratio
    data['charge_per_service'] = (data['MonthlyCharges'] / (data['num_services'] + 1)).round(2)

    # Total to Monthly charges ratio (effective months paid)
    data['total_to_monthly_ratio'] = (data['TotalCharges'] / (data['MonthlyCharges'] + 1e-4)).round(2)

    # Risk indicators (from syllabus Listing 7)
    data['is_month_to_month'] = (data['Contract'] == 'Month-to-month').astype(int)
    data['has_tech_support'] = (data['TechSupport'] == 'Yes').astype(int)
    data['has_online_security'] = (data['OnlineSecurity'] == 'Yes').astype(int)
    data['has_fiber_optic'] = (data['InternetService'] == 'Fiber optic').astype(int)
    data['high_monthly_charges'] = (data['MonthlyCharges'] > monthly_charges_q75).astype(int)
    data['paperless_and_echeck'] = (
        (data['PaperlessBilling'] == 'Yes') & (data['PaymentMethod'] == 'Electronic check')
    ).astype(int)

    return data


def generate_retention_recommendations(customer: dict, churn_proba: float, threshold: float = 0.5) -> list:
    """Generates targeted business retention recommendations for high-risk customers (Listing 7)."""
    if churn_proba <= threshold:
        return ["Клієнт задоволений сервісом (низький ризик відтоку). Рекомендовано підтримувати стандартну комунікацію."]

    recs = []
    contract = str(customer.get('Contract', ''))
    tech_support = str(customer.get('TechSupport', ''))
    monthly_charges = float(customer.get('MonthlyCharges', 0))
    online_security = str(customer.get('OnlineSecurity', ''))
    payment_method = str(customer.get('PaymentMethod', ''))
    tenure = int(customer.get('tenure', 0))
    internet = str(customer.get('InternetService', ''))

    if contract == 'Month-to-month':
        recs.append("Запропонувати перехід на річний контракт зі знижкою 15% на абонплату")
    if tech_support == 'No':
        recs.append("Підключити безкоштовну преміальну технічну підтримку на 3 місяці")
    if monthly_charges > 70.0:
        recs.append("Оптимізувати тариф: запропонувати спеціальний лояльний тариф або сімейний пакет")
    if online_security == 'No' and internet != 'No':
        recs.append("Подарувати безкоштовний пакет кібербезпеки та батьківського контролю на 6 місяців")
    if payment_method == 'Electronic check':
        recs.append("Стимулювати перехід на автоматичний банківський платіж із бонусом 50 грн")
    if tenure <= 6:
        recs.append("Програма адаптації нового клієнта (Welcome Onboarding): подвоєний обсяг швидкісного трафіку")

    if not recs:
        recs.append("Призначити персонального менеджера та надати промокод на 10% знижку")

    return recs[:4]


def calculate_potential_revenue_loss(df: pd.DataFrame, churn_probas: np.ndarray, threshold: float = 0.5) -> float:
    """Calculates potential annual revenue loss from high-risk customers ($)."""
    high_risk_mask = churn_probas > threshold
    if not np.any(high_risk_mask):
        return 0.0
    # Annual revenue loss = MonthlyCharges * 12 for customers predicted to churn
    monthly_losses = df.loc[high_risk_mask, 'MonthlyCharges']
    return float(np.sum(monthly_losses * 12))
