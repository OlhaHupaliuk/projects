"""
EDA Analysis and Chart Generation for Telco Customer Churn.
Course: Data Analysis Systems Design (Pavlyshenko B.M.)
Student: Hupaliuk Olha, FeI-46
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Style setup for professional academic figures
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def run_eda():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_path = os.path.join(base_dir, 'data', 'processed', 'cleaned_churn.csv')
    fig_dir = os.path.join(base_dir, 'reports', 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records for EDA.")

    # Colors
    c_retained = '#2b5c8f'
    c_churn = '#d9534f'

    # Figure 1: Target Churn Distribution
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
    counts = df['Churn'].value_counts()
    pcts = df['Churn'].value_counts(normalize=True) * 100
    labels = ['Залишились (No)', 'Відтік (Yes)']
    bars = ax.bar([0, 1], counts, color=[c_retained, c_churn], width=0.55, edgecolor='black', linewidth=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold')
    ax.set_ylabel('Кількість клієнтів', fontsize=11)
    ax.set_title('Розподіл цільової змінної Churn (Відтік)', fontsize=13, fontweight='bold', pad=12)
    for i, bar in enumerate(bars):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{h:,} ({pcts[i]:.1f}%)",
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'churn_distribution.png'))
    plt.close()

    # Figure 2: Churn by Contract Type
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    contract_churn = df.groupby('Contract')['Churn'].mean() * 100
    contract_counts = df.groupby('Contract')['Churn'].count()
    order = ['Month-to-month', 'One year', 'Two year']
    vals = [contract_churn[c] for c in order]
    bars = ax.bar(order, vals, color=['#e6550d', '#fdae6b', '#31a354'], width=0.55, edgecolor='black', linewidth=0.5)
    ax.axhline(df['Churn'].mean() * 100, color='red', linestyle='--', label=f"Середній відтік ({df['Churn'].mean()*100:.1f}%)")
    ax.set_ylabel('Частка відтоку (%)', fontsize=11)
    ax.set_title('Відтік клієнтів залежно від типу контракту', fontsize=13, fontweight='bold', pad=12)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{h:.1f}%",
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.legend(frameon=True)
    ax.set_ylim(0, max(vals) * 1.2)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'churn_by_contract.png'))
    plt.close()

    # Figure 3: Churn by Tech Support & Online Security
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    ts_churn = df.groupby('TechSupport')['Churn'].mean() * 100
    sec_churn = df.groupby('OnlineSecurity')['Churn'].mean() * 100

    ax1.bar(ts_churn.index, ts_churn.values, color=['#e7298a', '#7570b3', '#1b9e77'], width=0.5, edgecolor='black', linewidth=0.5)
    ax1.set_title('Відтік vs Технічна підтримка (TechSupport)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Частка відтоку (%)', fontsize=10)
    for p in ax1.patches:
        ax1.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height() + 1),
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax2.bar(sec_churn.index, sec_churn.values, color=['#e7298a', '#7570b3', '#1b9e77'], width=0.5, edgecolor='black', linewidth=0.5)
    ax2.set_title('Відтік vs Кібербезпека (OnlineSecurity)', fontsize=11, fontweight='bold')
    for p in ax2.patches:
        ax2.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height() + 1),
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'churn_by_services.png'))
    plt.close()

    # Figure 4: Monthly Charges by Churn
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    sns.kdeplot(data=df[df['Churn'] == 0]['MonthlyCharges'], label='Залишились (No)', fill=True, color=c_retained, alpha=0.3, ax=ax)
    sns.kdeplot(data=df[df['Churn'] == 1]['MonthlyCharges'], label='Відтік (Yes)', fill=True, color=c_churn, alpha=0.3, ax=ax)
    ax.set_title('Щомісячні нарахування (MonthlyCharges) за класами', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Щомісячна плата ($)', fontsize=11)
    ax.set_ylabel('Густина розподілу', fontsize=11)
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'charges_distribution.png'))
    plt.close()

    # Figure 5: Tenure Distribution (Early churn effect)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    sns.histplot(data=df, x='tenure', hue='Churn', palette=[c_retained, c_churn], multiple='stack', bins=30, ax=ax)
    ax.set_title('Розподіл стажу користувача (tenure у місяцях)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Кількість місяців у компанії (tenure)', fontsize=11)
    ax.set_ylabel('Кількість клієнтів', fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'tenure_distribution.png'))
    plt.close()

    # Figure 6: Correlation Heatmap with Churn
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'num_services',
                'charge_per_service', 'is_month_to_month', 'high_monthly_charges', 'Churn']
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, square=True,
                cbar_kws={'shrink': 0.8}, annot_kws={'size': 9})
    ax.set_title('Кореляційна матриця ключових ознак', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'correlation_matrix.png'))
    plt.close()

    print("All EDA figures saved successfully to reports/figures/.")

if __name__ == '__main__':
    run_eda()
