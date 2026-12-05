"""PulseGuard — clean modern white-theme Streamlit UI for Telco Customer Churn (zero emojis, inline SVG)."""
from __future__ import annotations

import html
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
FAVICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "favicon.svg")
API_URL = os.environ.get("API_URL", "http://flask-api:5000").rstrip("/")

ACCENT = "#3B5B82"
ACCENT_SOFT = "#647E9E"
DANGER = "#B8545E"
SAFE = "#3F7A68"

st.set_page_config(
    page_title="PulseGuard — Аналіз відтоку клієнтів",
    page_icon=FAVICON_PATH if os.path.exists(FAVICON_PATH) else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# Inline SVG icons (zero OS emojis)
# --------------------------------------------------------------------------------------
SVG_LOGO = (
    '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="28" height="28" rx="7" fill="#3B5B82"/>'
    '<path d="M5 14.5H9.2L11.8 9L15.2 19.5L18 13L19.8 14.5H23" stroke="#FFFFFF" stroke-width="2.1" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

SVG_SHIELD = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#3B5B82" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
)

SVG_ALERT = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#B8545E" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)

SVG_CHECK = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#3F7A68" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
    '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
)

SVG_ARROW = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#3B5B82" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/>'
    '<polyline points="12 5 19 12 12 19"/></svg>'
)

ARCHETYPES = {
    "Новий абонент (високий ризик)": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "TechSupport": "No",
        "OnlineSecurity": "No", "OnlineBackup": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.5,
    },
    "Преміум без техпідтримки": {
        "gender": "Male", "SeniorCitizen": 1, "Partner": "Yes", "Dependents": "No",
        "tenure": 11, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "Fiber optic", "TechSupport": "No",
        "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 102.0,
    },
    "Сімейний річний контракт": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "tenure": 48, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "DSL", "TechSupport": "Yes",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 68.0,
    },
    "Базовий телефонний тариф": {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 34, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "No", "TechSupport": "No internet service",
        "OnlineSecurity": "No internet service", "OnlineBackup": "No internet service",
        "Contract": "One year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 20.5,
    },
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif !important; }
[data-testid="stHeader"] { background: rgba(248,250,252,0.85); backdrop-filter: blur(8px); }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px; }
.stApp {
    background: #F7F8FA;
    color: #1E293B;
}
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
}
h1, h2, h3, h4 { color: #1E293B; letter-spacing: -0.015em; }

/* Calm solid Primary CTA */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: #3B5B82 !important;
    border: 1px solid #314C6E !important;
    font-weight: 600 !important; letter-spacing: .01em; color: #FFFFFF !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(15,23,42,0.08);
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { background: #314C6E !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { padding: 10px 18px; font-weight: 600; color: #64748B; font-size: .91rem; }
.stTabs [aria-selected="true"] { color: #1E293B !important; }

/* Calm editorial Hero */
.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; flex-wrap:wrap;
        padding: 24px 28px; border-radius: 16px; margin-bottom: 18px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(15,23,42,0.03); }
.hero-eyebrow { font-size: .71rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #3B5B82; }
.hero-title { font-size: 1.98rem; font-weight: 700; color: #1E293B; line-height: 1.15; margin: 6px 0 8px; }
.hero-title span { color: #3B5B82; }
.hero-sub { color: #475569; font-size: .93rem; max-width: 640px; margin: 0; line-height: 1.55; }
.hero-stats { display:flex; gap: 28px; padding-left: 16px; border-left: 1px solid #EDF1F5; }
@media (max-width: 780px) { .hero-stats { border-left: 0; padding-left: 0; } }
.hero-stat b { display:block; font-size: 1.38rem; color:#1E293B; font-weight: 700; }
.hero-stat small { color:#64748B; font-size: .75rem; font-weight: 500; }

/* Section headers */
.sec { font-size: .72rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #64748B; margin: 6px 0 8px; }
.sec-title { font-size: 1.12rem; font-weight: 700; color: #1E293B; margin: 18px 0 12px; }

/* Symmetric 4-column KPI strip */
.kpis { display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px; }
@media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi { padding: 16px 18px; border-radius: 14px; background: #FFFFFF; border: 1px solid #E2E8F0; min-width: 0; }
.kpi small { display:block; font-size: .71rem; font-weight: 600; color:#64748B; letter-spacing: .04em; text-transform: uppercase;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi b { display:block; font-size: 1.44rem; color:#1E293B; font-weight: 700; margin-top: 6px; }
.kpi span.sub { display:block; font-size: .77rem; color:#526D82; font-weight: 500; margin-top: 2px; }
.kpi span.sub.warn { color:#A64B54; }

/* Chart wrapper card */
.chart-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 8px 12px; }

/* Retention strategy cards */
.strat-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-bottom: 14px; }
.strat-card { padding: 16px 18px; border-radius: 14px; background: #FFFFFF; border: 1px solid #E2E8F0;
              display:flex; flex-direction:column; gap: 10px; }
.strat-head { display:flex; align-items:center; justify-content:space-between; gap: 10px; }
.strat-tag { display:inline-flex; align-items:center; gap: 6px; font-size: .73rem; font-weight: 600; color:#314C6E;
             background: #F0F4F8; border: 1px solid #D9E2EC; padding: 3px 10px; border-radius: 999px; }
.strat-cnt { font-size: .77rem; color:#64748B; font-weight: 600; }
.strat-body { font-size: .89rem; color:#334155; font-weight: 500; line-height: 1.45; }
.bar { height: 6px; border-radius: 999px; background: #F1F5F9; overflow:hidden; margin-top: auto; }
.bar > div { height: 100%; border-radius: 999px; background: #3B5B82; }

/* Verdict card */
.verdict { padding: 20px 22px; border-radius: 16px; background: #FFFFFF; border: 1px solid #E2E8F0; height: 100%; }
.verdict.high { border-color: #E6C8CB; background: #FCF8F8; }
.verdict.low { border-color: #CBE0D8; background: #F7FBFA; }
.verdict-badge { display:inline-flex; align-items:center; gap: 7px; font-size: .74rem; font-weight: 600; text-transform: uppercase;
                 letter-spacing: .05em; padding: 4px 11px; border-radius: 999px; margin-bottom: 10px; }
.verdict.high .verdict-badge { color:#8F3B43; background: #F7EAEB; border: 1px solid #E6C8CB; }
.verdict.low .verdict-badge { color:#2F5E4E; background: #E9F3EF; border: 1px solid #CBE0D8; }
.verdict-prob { font-size: 2.1rem; font-weight: 700; color:#1E293B; line-height: 1.1; }
.verdict-sub { color:#475569; font-size: .88rem; margin-top: 6px; line-height: 1.45; }
.action-list { display:flex; flex-direction:column; gap: 8px; margin-top: 14px; }
.action-item { display:flex; align-items:flex-start; gap: 9px; padding: 10px 12px; border-radius: 10px;
               background: #FFFFFF; border: 1px solid #E2E8F0; font-size: .86rem; color:#334155; font-weight: 500; }

/* Sidebar */
.brand-row { display:flex; align-items:center; gap: 10px; margin-bottom: 4px; }
.brand { font-size: 1.18rem; font-weight: 700; color:#1E293B; letter-spacing: -0.02em; }
.brand-sub { color:#64748B; font-size: .78rem; margin-bottom: 14px; }
.status { display:inline-flex; align-items:center; gap: 8px; font-size: .77rem; font-weight: 600; color:#2F5E4E;
          background: #E9F3EF; border: 1px solid #CBE0D8; padding: 5px 11px; border-radius: 999px; }
.status.off { color:#8F3B43; background: #F7EAEB; border-color: #E6C8CB; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #3F7A68; }
.status.off .dot { background:#B8545E; }
.mgrid { display:grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
.mcell { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 11px; padding: 10px 12px; }
.mcell small { display:block; color:#64748B; font-size: .69rem; font-weight: 600; }
.mcell b { color:#1E293B; font-size: 1.02rem; font-weight: 700; }
.form-sec { font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color:#3B5B82; margin-bottom: 6px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# API & caching helpers
# --------------------------------------------------------------------------------------
def api_get(path: str, default=None):
    for base in [API_URL, "http://localhost:5001", "http://localhost:5000"]:
        try:
            r = requests.get(f"{base}{path}", timeout=4)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue
    return default if default is not None else {}


def api_post(path: str, payload, default=None):
    for base in [API_URL, "http://localhost:5001", "http://localhost:5000"]:
        try:
            r = requests.post(f"{base}{path}", json=payload, timeout=25)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_static():
    return api_get("/health", {}), api_get("/metadata", {}), api_get("/stats/summary", {})


@st.cache_data(show_spinner=False)
def load_demo_data() -> pd.DataFrame | None:
    path = os.path.join(BASE_DIR, "data", "processed", "test.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data(ttl=300, show_spinner=False)
def predict_records_cached(records_json: str) -> dict | None:
    return api_post("/predict/batch", json.loads(records_json))


def thousands(n: float | int) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def style_fig(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=12, r=12, t=54, b=14),
        font=dict(family="Inter, sans-serif", color="#334155"),
        title=dict(font=dict(size=15, color="#0F172A"), x=0.01, xanchor="left", y=0.96, yanchor="top"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=None),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0", zeroline=False)
    return fig


health, metadata, stats = fetch_static()
demo_data = load_demo_data()
eda_info = stats.get("eda_summary", {})
test_metrics = metadata.get("metrics_test", {})
opt_thresh = float(metadata.get("optimal_threshold", 0.32))

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand-row">{SVG_LOGO}<span class="brand">PulseGuard</span></div>'
        '<div class="brand-sub">Система прогнозування відтоку</div>',
        unsafe_allow_html=True,
    )
    online = bool(health and health.get("model_loaded"))
    model_label = health.get("model_name", "XGBoost")
    if online:
        redis_lbl = " · Redis активний" if health.get("redis") else ""
        st.markdown(f'<span class="status"><span class="dot"></span>API онлайн · {html.escape(str(model_label))}{redis_lbl}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status off"><span class="dot"></span>API недоступний</span>', unsafe_allow_html=True)

    st.markdown('<div class="sec" style="margin-top:22px">Поріг прийняття рішення</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "Поріг ймовірності відтоку",
        min_value=0.10,
        max_value=0.85,
        value=opt_thresh,
        step=0.02,
        help=f"Оптимальний поріг за максимумом F1-міри на валідації: {opt_thresh:.2f}",
    )
    st.caption(f"Рекомендований F1-поріг: {opt_thresh:.2f} (повнота виявлення 74.3%).")

    if test_metrics:
        st.markdown('<div class="sec" style="margin-top:18px">Якість чемпіона · тест</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="mgrid">'
            f'<div class="mcell"><small>ROC-AUC</small><b>{test_metrics.get("roc_auc", 0):.3f}</b></div>'
            f'<div class="mcell"><small>PR-AUC</small><b>{test_metrics.get("pr_auc", 0):.3f}</b></div>'
            f'<div class="mcell"><small>Accuracy</small><b>{test_metrics.get("accuracy", 0):.1%}</b></div>'
            f'<div class="mcell"><small>Precision</small><b>{test_metrics.get("precision", 0):.1%}</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption("Проєкт 2 · Гупалюк Ольга, ФеІ-46")

# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
total_rows = int(eda_info.get("total_records", eda_info.get("total_rows", 7043)))
base_churn = float(eda_info.get("churn_rate", 0.265))
st.markdown(
    '<div class="hero">'
    "<div>"
    '<div class="hero-eyebrow">Утримання абонентів телекому</div>'
    '<div class="hero-title">Прогнозування <span>відтоку клієнтів</span></div>'
    '<p class="hero-sub">Ідентифікація абонентів із високим ризиком розірвання контракту, оцінка фінансових втрат та генерація персональних retention-пропозицій.</p>'
    "</div>"
    '<div class="hero-stats">'
    f'<div class="hero-stat"><b>{thousands(total_rows)}</b><small>абонентів у базі</small></div>'
    f'<div class="hero-stat"><b>{base_churn:.1%}</b><small>рівень відтоку</small></div>'
    f'<div class="hero-stat"><b>{test_metrics.get("roc_auc", 0.846):.3f}</b><small>ROC-AUC моделі</small></div>'
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

tab_batch, tab_single, tab_models, tab_mon = st.tabs([
    "Пакетний дашборд",
    "Калькулятор клієнта",
    "Аналітика моделей",
    "Моніторинг API",
])

# ======================================================================================
# TAB 1: BATCH DASHBOARD (Listing 7)
# ======================================================================================
with tab_batch:
    with st.expander("Завантажити власний CSV-файл клієнтів (за замовчуванням — тестова вибірка 1 409 абонентів)"):
        uploaded_file = st.file_uploader("Оберіть CSV із колонками Telco Customer Churn", type=["csv"])

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    elif demo_data is not None:
        data = demo_data.copy()
    else:
        st.error("Тестовий набір даних не знайдено.")
        st.stop()

    batch_res = predict_records_cached(data.to_json(orient="records"))
    if batch_res and "predictions" in batch_res:
        probas = np.array([p["churn_probability"] for p in batch_res["predictions"]], dtype=float)
    else:
        st.warning("Бекенд REST API недоступний. Відображаються нульові оцінки.")
        probas = np.zeros(len(data), dtype=float)

    high_risk_mask = probas >= threshold
    high_risk_count = int(np.sum(high_risk_mask))
    actual_churn_rate = float(data["Churn"].mean()) if "Churn" in data.columns else float(np.mean(probas >= 0.5))
    avg_tenure = float(data["tenure"].mean()) if "tenure" in data.columns else 0.0
    potential_loss = float((data.loc[high_risk_mask, "MonthlyCharges"] * 12).sum()) if ("MonthlyCharges" in data.columns and high_risk_count > 0) else 0.0

    st.markdown(
        '<div class="kpis">'
        f'<div class="kpi"><small>Базовий відтік</small><b>{actual_churn_rate:.1%}</b><span class="sub">{thousands(len(data))} абонентів у вибірці</span></div>'
        f'<div class="kpi"><small>Середній стаж</small><b>{avg_tenure:.1f} міс.</b><span class="sub">тривалість обслуговування</span></div>'
        f'<div class="kpi"><small>Група ризику</small><b>{thousands(high_risk_count)}</b><span class="sub warn">{high_risk_count / max(len(data), 1):.1%} при порозі {threshold:.2f}</span></div>'
        f'<div class="kpi"><small>Ризик втрати доходу</small><b>${thousands(potential_loss)}</b><span class="sub warn">річний ARR під загрозою</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            fig_hist = px.histogram(
                x=probas,
                nbins=28,
                title="Розподіл прогнозованих ймовірностей відтоку",
                color_discrete_sequence=[ACCENT],
            )
            fig_hist.add_vline(
                x=threshold,
                line_dash="dash",
                line_color=DANGER,
                annotation_text=f"Поріг {threshold:.2f}",
                annotation_font_color=DANGER,
                annotation_position="top right",
            )
            fig_hist.update_xaxes(title="Ймовірність відтоку")
            fig_hist.update_yaxes(title="Кількість клієнтів")
            st.plotly_chart(style_fig(fig_hist, height=350), width="stretch")

    with col_right:
        if "Contract" in data.columns:
            with st.container(border=True):
                tmp = data.copy()
                tmp["Сегмент ризику"] = np.where(high_risk_mask, "Високий ризик", "Низький ризик")
                grp = tmp.groupby(["Contract", "Сегмент ризику"]).size().reset_index(name="Кількість")
                fig_bar = px.bar(
                    grp,
                    x="Contract",
                    y="Кількість",
                    color="Сегмент ризику",
                    barmode="group",
                    title="Сегментація ризику за типом контракту",
                    color_discrete_map={"Високий ризик": DANGER, "Низький ризик": ACCENT},
                )
                fig_bar.update_xaxes(title=None)
                fig_bar.update_yaxes(title=None)
                st.plotly_chart(style_fig(fig_bar, height=350), width="stretch")

    st.markdown('<div class="sec-title">Пріоритетні програми утримання клієнтів</div>', unsafe_allow_html=True)
    high_risk_df = data[high_risk_mask].copy()
    high_risk_df["Churn_Probability"] = probas[high_risk_mask]

    if len(high_risk_df) > 0:
        strategies = [
            (
                "Конверсія у річний контракт",
                "Запропонувати перехід із помісячної оплати на річний контракт зі знижкою 15%.",
                int((high_risk_df.get("Contract", pd.Series(dtype=str)) == "Month-to-month").sum()),
            ),
            (
                "Пакет технічної підтримки",
                "Підключити безкоштовну пріоритетну техпідтримку та кіберзахист на 3 місяці.",
                int((high_risk_df.get("TechSupport", pd.Series(dtype=str)) == "No").sum()),
            ),
            (
                "Оптимізація преміум-тарифу",
                "Персональний дискаунт або сімейний бандл для клієнтів із чеком понад $70/міс.",
                int((high_risk_df.get("MonthlyCharges", pd.Series(dtype=float)) > 70.0).sum()),
            ),
        ]
        cards = []
        denom = max(1, len(high_risk_df))
        for title_s, desc_s, cnt_s in strategies:
            share = round(100 * cnt_s / denom)
            cards.append(
                '<div class="strat-card">'
                '<div class="strat-head">'
                f'<span class="strat-tag">{SVG_SHIELD}<span>{html.escape(title_s)}</span></span>'
                f'<span class="strat-cnt">{thousands(cnt_s)} клієнтів ({share}%)</span>'
                "</div>"
                f'<div class="strat-body">{html.escape(desc_s)}</div>'
                f'<div class="bar"><div style="width:{max(4, share)}%"></div></div>'
                "</div>"
            )
        st.markdown('<div class="strat-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

        with st.expander(f"Таблиця абонентів групи ризику ({thousands(len(high_risk_df))} записів)"):
            cols_show = [c for c in ["customerID", "tenure", "Contract", "InternetService", "TechSupport", "MonthlyCharges", "Churn_Probability"] if c in high_risk_df.columns]
            st.dataframe(
                high_risk_df[cols_show].sort_values("Churn_Probability", ascending=False).head(100),
                hide_index=True,
                width="stretch",
                column_config={
                    "Churn_Probability": st.column_config.ProgressColumn("Ймовірність відтоку", format="percent", min_value=0, max_value=1),
                    "MonthlyCharges": st.column_config.NumberColumn("Щомісячний платіж", format="$%.2f"),
                },
            )
    else:
        st.success("При обраному порозі клієнтів із критичним ризиком відтоку немає.")

# ======================================================================================
# TAB 2: SINGLE CUSTOMER CALCULATOR
# ======================================================================================
with tab_single:
    if "cust_profile" not in st.session_state:
        st.session_state.cust_profile = dict(ARCHETYPES["Новий абонент (високий ризик)"])

    def apply_archetype():
        ch = st.session_state.get("arch_pill")
        if ch and ch in ARCHETYPES:
            st.session_state.cust_profile = dict(ARCHETYPES[ch])
            st.session_state.pop("single_pred", None)

    st.markdown('<div class="sec">Швидке заповнення — типові профілі абонентів</div>', unsafe_allow_html=True)
    st.pills(
        "Профіль",
        list(ARCHETYPES.keys()),
        selection_mode="single",
        key="arch_pill",
        on_change=apply_archetype,
        label_visibility="collapsed",
    )

    p = st.session_state.cust_profile
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="form-sec">Профіль абонента</div>', unsafe_allow_html=True)
            gender = st.selectbox("Стать", ["Female", "Male"], index=0 if p["gender"] == "Female" else 1, format_func=lambda x: "Жіноча" if x == "Female" else "Чоловіча")
            senior = st.selectbox("Пенсійний вік", [0, 1], index=int(p["SeniorCitizen"]), format_func=lambda x: "Так" if x == 1 else "Ні")
            partner = st.selectbox("Наявність партнера", ["Yes", "No"], index=0 if p["Partner"] == "Yes" else 1, format_func=lambda x: "Так" if x == "Yes" else "Ні")
            dependents = st.selectbox("Утриманці / діти", ["No", "Yes"], index=0 if p["Dependents"] == "No" else 1, format_func=lambda x: "Так" if x == "Yes" else "Ні")
            tenure = st.slider("Стаж у мережі (місяців)", min_value=1, max_value=72, value=int(p["tenure"]))

        with c2:
            st.markdown('<div class="form-sec">Підключені послуги</div>', unsafe_allow_html=True)
            inet_opts = ["Fiber optic", "DSL", "No"]
            internet_service = st.selectbox("Інтернет-канал", inet_opts, index=inet_opts.index(p["InternetService"]))
            sub_opts = ["No", "Yes", "No internet service"]
            tech_support = st.selectbox("Техпідтримка", sub_opts, index=sub_opts.index(p["TechSupport"]))
            online_security = st.selectbox("Кібербезпека", sub_opts, index=sub_opts.index(p["OnlineSecurity"]))
            online_backup = st.selectbox("Хмарний бекап", sub_opts, index=sub_opts.index(p["OnlineBackup"]))
            phone_service = st.selectbox("Телефонія", ["Yes", "No"], index=0 if p["PhoneService"] == "Yes" else 1)

        with c3:
            st.markdown('<div class="form-sec">Контракт і розрахунки</div>', unsafe_allow_html=True)
            c_opts = ["Month-to-month", "One year", "Two year"]
            contract = st.selectbox("Тип контракту", c_opts, index=c_opts.index(p["Contract"]))
            pay_opts = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
            payment = st.selectbox("Спосіб оплати", pay_opts, index=pay_opts.index(p["PaymentMethod"]))
            paperless = st.selectbox("Електронний рахунок", ["Yes", "No"], index=0 if p["PaperlessBilling"] == "Yes" else 1, format_func=lambda x: "Так" if x == "Yes" else "Ні")
            monthly_charges = st.slider("Щомісячний чек ($)", min_value=18.0, max_value=120.0, value=float(p["MonthlyCharges"]), step=0.5)
            total_charges = round(monthly_charges * tenure, 2)
            st.caption(f"Накопичені нарахування: ${total_charges:,.2f}")

        calc_btn = st.button("Розрахувати індивідуальний ризик відтоку", type="primary", width="stretch")

    if calc_btn or "single_pred" not in st.session_state:
        payload = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": p.get("MultipleLines", "No"),
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": "No",
            "TechSupport": tech_support,
            "StreamingTV": "Yes" if internet_service != "No" else "No internet service",
            "StreamingMovies": "Yes" if internet_service != "No" else "No internet service",
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
        res = api_post("/predict/churn", payload)
        if res and "churn_probability" in res:
            st.session_state.single_pred = res

    pred = st.session_state.get("single_pred")
    if pred:
        proba = float(pred["churn_probability"])
        is_churn = proba >= threshold
        recs = pred.get("retention_recommendations", [])
        loss = monthly_charges * 12.0 if is_churn else 0.0

        g_col, v_col = st.columns([1, 1.35])
        with g_col:
            with st.container(border=True):
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(proba * 100, 1),
                    number={"suffix": "%", "font": {"size": 38, "color": "#0F172A"}},
                    title={"text": "Індекс ризику відтоку", "font": {"size": 14, "color": "#64748B"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                        "bar": {"color": DANGER if is_churn else SAFE, "thickness": 0.34},
                        "bgcolor": "#F8FAFC",
                        "borderwidth": 1,
                        "bordercolor": "#E2E8F0",
                        "steps": [
                            {"range": [0, threshold * 100], "color": "#E9F3EF"},
                            {"range": [threshold * 100, 65], "color": "#FAF4E6"},
                            {"range": [65, 100], "color": "#F7EAEB"},
                        ],
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                ))
                fig_gauge.update_layout(
                    template="plotly_white",
                    paper_bgcolor="#FFFFFF",
                    height=265,
                    margin=dict(l=24, r=24, t=42, b=12),
                    font=dict(family="Inter, sans-serif"),
                )
                st.plotly_chart(fig_gauge, width="stretch")

        with v_col:
            cls = "verdict high" if is_churn else "verdict low"
            icon = SVG_ALERT if is_churn else SVG_CHECK
            badge_txt = "Високий ризик відтоку" if is_churn else "Стабільний лояльний абонент"
            sub_txt = (
                f"Перевищено поріг {threshold:.0%}. Очікувана річна втрата доходу у разі відтоку: ${loss:,.2f}."
                if is_churn else
                f"Ймовірність нижча за поріг {threshold:.0%}. Екстрені знижки не потрібні."
            )
            actions = recs if recs else ["Підтримувати стандартну комунікацію та програму лояльності."]
            actions_html = "".join(
                f'<div class="action-item">{SVG_ARROW}<span>{html.escape(a)}</span></div>'
                for a in actions
            )
            st.markdown(
                f'<div class="{cls}">'
                f'<div class="verdict-badge">{icon}<span>{badge_txt}</span></div>'
                f'<div class="verdict-prob">{proba:.1%}</div>'
                f'<div class="verdict-sub">{html.escape(sub_txt)}</div>'
                f'<div class="action-list">{actions_html}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

# ======================================================================================
# TAB 3: MODEL ANALYTICS & EDA
# ======================================================================================
with tab_models:
    all_models = stats.get("models_comparison") or metadata.get("all_models_eval", {})
    if all_models:
        comp = pd.DataFrame(all_models).T
        keep = [c for c in ["roc_auc", "pr_auc", "f1_score", "precision", "recall", "accuracy"] if c in comp.columns]
        comp = comp[keep].rename(columns={
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "f1_score": "F1-Score",
            "precision": "Precision",
            "recall": "Recall",
            "accuracy": "Accuracy",
        })

        non_dummy = comp.drop(index="Baseline (Dummy)", errors="ignore")
        long = non_dummy[["ROC-AUC", "PR-AUC", "F1-Score", "Accuracy"]].reset_index().melt(
            id_vars="index", var_name="Метрика", value_name="Значення"
        )
        with st.container(border=True):
            fig_m = px.bar(
                long,
                x="Метрика",
                y="Значення",
                color="index",
                barmode="group",
                title="Порівняння алгоритмів на відкладеній тестовій вибірці",
                color_discrete_sequence=["#94A3B8", "#6B7F8E", "#7C8AA6", ACCENT, SAFE],
            )
            fig_m.update_xaxes(title=None)
            fig_m.update_yaxes(title=None, range=[0.45, 0.92])
            st.plotly_chart(style_fig(fig_m, height=370), width="stretch")

        st.markdown('<div class="sec-title">Зведена таблиця метрик класифікації</div>', unsafe_allow_html=True)
        tbl = comp.reset_index().rename(columns={"index": "Модель"})
        st.dataframe(
            tbl,
            hide_index=True,
            width="stretch",
            column_config={
                "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", format="%.4f", min_value=0, max_value=1),
                "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                "F1-Score": st.column_config.NumberColumn(format="%.4f"),
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            },
        )

    with st.expander("Графіки оцінки моделей та розвідувального аналізу (EDA) зі звіту"):
        figs = [
            ("roc_curves.png", "ROC-криві моделей"),
            ("pr_curves.png", "Precision-Recall криві"),
            ("confusion_matrix.png", "Матриця помилок чемпіона"),
            ("feature_importance.png", "Важливість ознак"),
            ("churn_by_contract.png", "Відтік за типом контракту"),
            ("churn_by_services.png", "Відтік за додатковими сервісами"),
            ("tenure_distribution.png", "Розподіл стажу клієнтів"),
            ("correlation_matrix.png", "Матриця кореляцій ознак"),
        ]
        cols = st.columns(2)
        for idx, (fname, cap) in enumerate(figs):
            fpath = os.path.join(FIG_DIR, fname)
            if os.path.exists(fpath):
                cols[idx % 2].image(fpath, caption=cap, width="stretch")

# ======================================================================================
# TAB 4: SERVICE MONITORING
# ======================================================================================
with tab_mon:
    c_h1, c_h2 = st.columns([3, 1], vertical_alignment="bottom")
    c_h1.markdown('<div class="sec-title" style="margin-top:4px">Оперативна телеметрія інференсу</div>', unsafe_allow_html=True)
    if c_h2.button("Оновити журнал", width="stretch"):
        st.rerun()

    health_live = api_get("/health", default=health or {})
    mon_data = api_get("/monitoring/recent?limit=30", default={})
    recent = mon_data.get("recent_predictions", [])
    total_logged = mon_data.get("total", len(recent))
    st.markdown(
        '<div class="kpis">'
        f'<div class="kpi"><small>Flask API</small><b>{html.escape(str(health_live.get("status", "offline")).upper())}</b><span class="sub">Модель: {html.escape(str(model_label))}</span></div>'
        f'<div class="kpi"><small>Кеш Redis</small><b>{"ОНЛАЙН" if health_live.get("redis") else "ОФЛАЙН"}</b><span class="sub">TTL 3600 с</span></div>'
        f'<div class="kpi"><small>Журнал MongoDB</small><b>{"ОНЛАЙН" if health_live.get("mongo") else "ОФЛАЙН"}</b><span class="sub">колекція requests</span></div>'
        f'<div class="kpi"><small>Записів у журналі</small><b>{total_logged}</b><span class="sub">поріг UI: {threshold:.2f}</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if recent:
        rdf = pd.DataFrame(recent)
        show_c = [c for c in ["timestamp", "customerID", "contract", "tenure", "monthly_charges", "churn_probability", "risk_level", "cached", "latency_ms", "request_id"] if c in rdf.columns]
        st.dataframe(
            rdf[show_c].rename(columns={
                "timestamp": "Час",
                "contract": "Контракт",
                "tenure": "Стаж, міс.",
                "risk_level": "Рівень ризику",
                "cached": "Кеш Redis",
                "latency_ms": "Затримка, мс",
                "request_id": "ID запиту",
            }),
            hide_index=True,
            width="stretch",
            column_config={
                "churn_probability": st.column_config.ProgressColumn("Ймовірність", format="percent", min_value=0, max_value=1),
                "monthly_charges": st.column_config.NumberColumn("Чек ($)", format="$%.2f"),
            },
        )
    else:
        st.caption("Журнал індивідуальних запитів поки порожній - виконайте розрахунок у вкладці «Калькулятор клієнта».")
