"""GlucoSense — calm clinical light-theme Streamlit UI for CGM Glucose Forecasting & Yuwell Anytime CSV Analytics."""
from __future__ import annotations

import html
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:5003").rstrip("/")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
SAMPLE_DIR = os.path.join(BASE_DIR, "data", "processed", "sample_patients")
FAVICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "favicon.svg")

SAGE = "#2E6F65"
SLATE = "#5C7385"
AMBER = "#C07D45"
ROSE = "#B84A54"

SIM_SCENARIOS = {
    "Нічне зниження (ризик гіпоглікемії)": {
        "glucose_now": 4.3, "lag_15m": 4.9, "lag_30m": 5.5, "lag_45m": 6.0,
        "lag_60m": 6.4, "lag_90m": 6.8, "lag_120m": 7.1, "hour": 3.0,
    },
    "Постпрандіальний ріст (після їжі)": {
        "glucose_now": 9.6, "lag_15m": 8.4, "lag_30m": 7.2, "lag_45m": 6.3,
        "lag_60m": 5.9, "lag_90m": 5.8, "lag_120m": 5.7, "hour": 13.5,
    },
    "Стабільна нормоглікемія": {
        "glucose_now": 6.1, "lag_15m": 6.0, "lag_30m": 6.2, "lag_45m": 6.1,
        "lag_60m": 5.9, "lag_90m": 6.0, "lag_120m": 6.1, "hour": 11.0,
    },
    "Зниження після тренування": {
        "glucose_now": 4.6, "lag_15m": 5.4, "lag_30m": 6.3, "lag_45m": 7.1,
        "lag_60m": 7.8, "lag_90m": 8.2, "lag_120m": 8.4, "hour": 18.5,
    },
}

FEATURE_LABELS = {
    "glucose_now": "Поточна глюкоза (y_t)",
    "lag_15m": "Лаг -15 хв",
    "lag_30m": "Лаг -30 хв",
    "lag_45m": "Лаг -45 хв",
    "lag_60m": "Лаг -60 хв",
    "lag_90m": "Лаг -90 хв",
    "lag_120m": "Лаг -120 хв",
    "delta_15m": "Приріст за 15 хв",
    "delta_30m": "Приріст за 30 хв",
    "roc_15m": "Швидкість зміни (ммоль/л/хв)",
    "accel_30m": "Прискорення глюкози (2-га похідна)",
    "roll_mean_60m": "Ковзне середнє (60 хв)",
    "roll_std_60m": "Варіабельність std (60 хв)",
    "roll_min_120m": "Мінімум за 2 год",
    "roll_max_120m": "Максимум за 2 год",
    "hour_sin": "Добовий цикл (sin години)",
    "hour_cos": "Добовий цикл (cos години)",
    "medical_risk_index": "Композитний індекс ризику",
}

st.set_page_config(
    page_title="GlucoSense — Прогнозування рівня глюкози CGM",
    page_icon=FAVICON_PATH if os.path.exists(FAVICON_PATH) else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# Calm inline SVG icons (zero OS emojis)
# --------------------------------------------------------------------------------------
SVG_LOGO = (
    '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="28" height="28" rx="7" fill="#2E6F65"/>'
    '<path d="M14 5.8C14 5.8 8.3 12.2 8.3 16.3C8.3 19.45 10.85 22 14 22C17.15 22 19.7 19.45 19.7 16.3C19.7 12.2 14 5.8 14 5.8Z" '
    'stroke="#F6F8F7" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M10.4 16.3H12.5L13.5 14L14.9 18.3L15.9 16.3H17.6" stroke="#F6F8F7" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

SVG_CHECK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>'
)

SVG_ALERT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)

SVG_ARROW = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2E6F65" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/>'
    '<polyline points="12 5 19 12 12 19"/></svg>'
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif !important; }
[data-testid="stHeader"] { background: rgba(246,248,247,0.88); backdrop-filter: blur(8px); }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }
.stApp { background: #F6F8F7; color: #1A2421; }
section[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #E2E8E5; }
h1, h2, h3, h4 { color: #1A2421; letter-spacing: -0.015em; font-weight: 700; }

/* Calm solid primary button */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: #2E6F65 !important;
    border: 1px solid #245850 !important;
    font-weight: 600 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(26,36,33,0.08);
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { background: #245850 !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #E2E8E5; }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; font-weight: 600; color: #64746F; font-size: .91rem; }
.stTabs [aria-selected="true"] { color: #1A2421 !important; }

/* Calm Clinical Hero */
.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; flex-wrap:wrap;
        padding: 24px 28px; border-radius: 16px; margin-bottom: 16px;
        background: #FFFFFF; border: 1px solid #E2E8E5;
        box-shadow: 0 1px 3px rgba(26,36,33,0.03); }
.hero-eyebrow { font-size: .71rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #2E6F65; }
.hero-title { font-size: 1.95rem; font-weight: 700; color: #1A2421; line-height: 1.15; margin: 6px 0 8px; }
.hero-title span { color: #2E6F65; }
.hero-sub { color: #4B5B56; font-size: .93rem; max-width: 640px; margin: 0; line-height: 1.55; }
.hero-stats { display:flex; gap: 28px; padding-left: 16px; border-left: 1px solid #E8ECEA; }
@media (max-width: 780px) { .hero-stats { border-left: 0; padding-left: 0; } }
.hero-stat b { display:block; font-size: 1.38rem; color:#1A2421; font-weight: 700; }
.hero-stat small { color:#64746F; font-size: .75rem; }

/* Section titles */
.sec { font-size: .72rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #64746F; margin: 6px 0 8px; }
.sec-title { font-size: 1.1rem; font-weight: 700; color: #1A2421; margin: 16px 0 10px; }
.form-sec { font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color:#2E6F65; margin: 4px 0 8px; }

/* Symmetric 4-column KPI strip */
.kpis { display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px; }
@media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi { padding: 16px 18px; border-radius: 14px; background: #FFFFFF; border: 1px solid #E2E8E5; min-width: 0; }
.kpi small { display:block; font-size: .71rem; font-weight: 600; color:#64746F; letter-spacing: .04em; text-transform: uppercase;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi b { display:block; font-size: 1.44rem; color:#1A2421; font-weight: 700; margin-top: 6px; }
.kpi span.sub { display:block; font-size: .77rem; color:#5C7385; margin-top: 2px; }
.kpi span.sub.ok { color:#2E6F65; font-weight: 500; }
.kpi span.sub.warn { color:#B84A54; font-weight: 500; }

/* Forecast & Clinical Alert Card */
.fc-card { padding: 22px; border-radius: 16px; background: #FFFFFF; border: 1px solid #DCE3E0;
           box-shadow: 0 2px 12px rgba(26,36,33,0.03); }
.fc-pair { display:grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 10px 0 16px; }
.fc-box { padding: 12px 14px; border-radius: 12px; background: #F8FAF9; border: 1px solid #E4EAE7; }
.fc-box small { display:block; font-size: .71rem; font-weight: 600; text-transform: uppercase; color:#64746F; }
.fc-box b { display:block; font-size: 1.32rem; color:#1A2421; font-weight: 700; margin-top: 3px; white-space: nowrap; }
.fc-box span { font-size: .74rem; color:#64746F; }

.risk-row { margin-bottom: 12px; }
.risk-head { display:flex; justify-content:space-between; align-items:baseline; gap: 10px; font-size: .79rem; color:#4B5B56; margin-bottom: 4px; font-weight: 500; }
.risk-head b { white-space: nowrap; color:#1A2421; }
.risk-bar { height: 7px; border-radius: 999px; background: #EDF1EF; overflow:hidden; }
.risk-fill-hypo { height: 100%; border-radius: 999px; background: #B84A54; }
.risk-fill-hyper { height: 100%; border-radius: 999px; background: #C07D45; }

.alert-banner { padding: 12px 14px; border-radius: 11px; display:flex; align-items:center; gap: 9px; font-size: .85rem; font-weight: 600; margin: 14px 0 10px; }
.alert-in_range { background: #ECF5F2; color: #204E46; border: 1px solid #CBE2DB; }
.alert-hypo_alert { background: #FAEDEE; color: #8C353E; border: 1px solid #E8C5C8; }
.alert-hyper_alert { background: #FAF3E8; color: #855727; border: 1px solid #E6D3B8; }

.adv-item { display:flex; align-items:flex-start; gap: 8px; font-size: .83rem; color:#33423E; line-height: 1.45; margin-bottom: 7px; }

/* Time-in-range stacked bar */
.tir-bar { display:flex; height: 22px; border-radius: 8px; overflow:hidden; border: 1px solid #E2E8E5; margin: 10px 0 8px; }
.tir-seg { height: 100%; display:flex; align-items:center; justify-content:center; color:#FFFFFF; font-size: .72rem; font-weight: 600; }
.tir-legend { display:flex; flex-wrap:wrap; gap: 16px; font-size: .8rem; color:#4B5B56; margin-bottom: 12px; }
.tir-dot { display:inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }

/* Sidebar */
.brand-row { display:flex; align-items:center; gap: 10px; margin-bottom: 4px; }
.brand { font-size: 1.18rem; font-weight: 700; color:#1A2421; letter-spacing: -0.02em; }
.brand-sub { color:#64746F; font-size: .78rem; margin-bottom: 14px; }
.status { display:inline-flex; align-items:center; gap: 8px; font-size: .77rem; font-weight: 600; color:#23544C;
          background: #ECF5F2; border: 1px solid #CBE2DB; padding: 5px 11px; border-radius: 999px; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #2E6F65; }
.mgrid { display:grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
.mcell { background: #F8FAF9; border: 1px solid #E2E8E5; border-radius: 11px; padding: 10px 12px; }
.mcell small { display:block; color:#64746F; font-size: .69rem; font-weight: 600; }
.mcell b { color:#1A2421; font-size: 1.02rem; font-weight: 700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# API helpers
# --------------------------------------------------------------------------------------
def api_get(path: str):
    for base in [API_URL, "http://localhost:5003", "http://localhost:5000"]:
        try:
            r = requests.get(f"{base}{path}", timeout=8)
            if r.ok:
                return r.json()
        except Exception:
            continue
    return None


def api_post(path: str, payload: dict):
    for base in [API_URL, "http://localhost:5003", "http://localhost:5000"]:
        try:
            return requests.post(f"{base}{path}", json=payload, timeout=15)
        except Exception:
            continue
    return None


@st.cache_data(ttl=180, show_spinner=False)
def load_static():
    return api_get("/health"), api_get("/metadata"), api_get("/stats/summary")


@st.cache_data(ttl=180, show_spinner=False)
def fetch_sample_analysis(sample_id: str):
    return api_get(f"/samples/{sample_id}")


def thousands(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=12, r=12, t=50, b=14),
        font=dict(family="Inter, sans-serif", color="#33423E"),
        title=dict(font=dict(size=14, color="#1A2421"), x=0.01, xanchor="left", y=0.96, yanchor="top"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=None),
    )
    fig.update_xaxes(gridcolor="#F0F3F2", linecolor="#E2E8E5", zeroline=False)
    fig.update_yaxes(gridcolor="#F0F3F2", linecolor="#E2E8E5", zeroline=False)
    return fig


def render_forecast_card(fc: dict) -> None:
    adv = fc["advice"]
    lvl = adv["level"]
    ic = SVG_CHECK if lvl == "in_range" else SVG_ALERT
    hypo_pct = min(100, max(1, round(fc["hypo_prob_60m"] * 100, 1)))
    hyper_pct = min(100, max(1, round(fc["hyper_prob_60m"] * 100, 1)))
    actions_html = "".join(
        f'<div class="adv-item">{SVG_ARROW}<span>{html.escape(a)}</span></div>'
        for a in adv["actions"]
    )
    st.markdown(
        '<div class="fc-card">'
        '<div class="form-sec" style="margin-top:0">Прогноз рівня глюкози (Ансамбль)</div>'
        '<div class="fc-pair">'
        '<div class="fc-box">'
        '<small>Через 30 хвилин</small>'
        f'<b>{fc["pred_30m_mmol"]:.1f} ммоль/л</b>'
        f'<span>90%: {fc["range_30m_mmol"]["min"]:.1f}–{fc["range_30m_mmol"]["max"]:.1f}</span>'
        "</div>"
        '<div class="fc-box">'
        '<small>Через 60 хвилин</small>'
        f'<b>{fc["pred_60m_mmol"]:.1f} ммоль/л</b>'
        f'<span>90%: {fc["range_60m_mmol"]["min"]:.1f}–{fc["range_60m_mmol"]["max"]:.1f}</span>'
        "</div>"
        "</div>"
        '<div class="risk-row">'
        f'<div class="risk-head"><span>Ризик гіпоглікемії (&lt; 3.9, 60 хв)</span><b>{fc["hypo_prob_60m"]:.1%}</b></div>'
        f'<div class="risk-bar"><div class="risk-fill-hypo" style="width:{hypo_pct}%"></div></div>'
        "</div>"
        '<div class="risk-row">'
        f'<div class="risk-head"><span>Ризик гіперглікемії (&gt; 10.0, 60 хв)</span><b>{fc["hyper_prob_60m"]:.1%}</b></div>'
        f'<div class="risk-bar"><div class="risk-fill-hyper" style="width:{hyper_pct}%"></div></div>'
        "</div>"
        f'<div class="alert-banner alert-{lvl}">{ic}<span>{html.escape(adv["title"])}</span></div>'
        f"{actions_html}"
        "</div>",
        unsafe_allow_html=True,
    )


health, meta, stats = load_static()
if not health or not health.get("model_loaded"):
    st.error("Сервіс аналізу CGM недоступний. Перевірте стан контейнера flask-api.")
    st.stop()

eda = stats["eda"]
comp_all = stats["model_comparison"]
samples = stats["sample_patients"]

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand-row">{SVG_LOGO}<span class="brand">GlucoSense</span></div>'
        '<div class="brand-sub">Аналітика CGM · Yuwell Anytime / CSV</div>',
        unsafe_allow_html=True,
    )
    redis_lbl = " · Redis активний" if health.get("redis") else ""
    st.markdown(f'<span class="status"><span class="dot"></span>Сервіс онлайн{redis_lbl}</span>', unsafe_allow_html=True)

    m30 = meta.get("metrics_30m", {})
    hypo_m = meta.get("hypo_metrics", {})
    st.markdown('<div class="sec" style="margin-top:20px">Точність на нових пацієнтах</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mgrid">'
        f'<div class="mcell"><small>RMSE (+30 хв)</small><b>{m30.get("RMSE", 0):.2f} ммоль</b></div>'
        f'<div class="mcell"><small>Зони A+B Кларка</small><b>{m30.get("Clarke_AB_pct", 0):.1f}%</b></div>'
        f'<div class="mcell"><small>R² (+30 хв)</small><b>{m30.get("R2", 0):.3f}</b></div>'
        f'<div class="mcell"><small>Гіпо ROC-AUC</small><b>{hypo_m.get("ROC_AUC", 0):.3f}</b></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    yuwell_sample_path = os.path.join(SAMPLE_DIR, "yuwell_anytime_sensor_3min.csv")
    if os.path.exists(yuwell_sample_path):
        st.markdown('<div class="sec" style="margin-top:20px">Шаблон CSV сенсора</div>', unsafe_allow_html=True)
        with open(yuwell_sample_path, "rb") as f_dl:
            st.download_button(
                "Завантажити приклад CSV (Yuwell 3 хв)",
                data=f_dl.read(),
                file_name="yuwell_anytime_sensor_3min.csv",
                mime="text/csv",
                use_container_width=True,
            )

    st.divider()
    st.caption("Проєкт 4 (Медична діагностика) · Гупалюк Ольга, ФеІ-46")

# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
st.markdown(
    '<div class="hero">'
    "<div>"
    '<div class="hero-eyebrow">Безперервний моніторинг глюкози · Проєкт 5 методички</div>'
    '<div class="hero-title">Прогнозування глікемії та <span>раннє попередження ризиків</span></div>'
    '<p class="hero-sub">Аналіз CSV-експортів сенсорів безперервного моніторингу (Yuwell Anytime, Glooko, Libre), розрахунок міжнародних показників AGP та прогноз рівня цукру на 30–60 хвилин вперед.</p>'
    "</div>"
    '<div class="hero-stats">'
    f'<div class="hero-stat"><b>{thousands(eda["n_raw_readings"])}</b><small>CGM-вимірювань</small></div>'
    f'<div class="hero-stat"><b>{eda["n_patients"]}</b><small>пацієнтів (T1/T2)</small></div>'
    f'<div class="hero-stat"><b>{hypo_m.get("ROC_AUC", 0.971):.3f}</b><small>ROC-AUC гіпо-ризику</small></div>'
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

tab_csv, tab_sim, tab_agp, tab_eval, tab_mon = st.tabs([
    "Сенсор та CSV-аналіз",
    "Симулятор прогнозу",
    "Добовий профіль AGP",
    "Якість моделей та EDA",
    "Моніторинг сервісу",
])

# ======================================================================================
# TAB 1: SENSOR & CSV ANALYZER (Yuwell Anytime / Clinical Samples)
# ======================================================================================
with tab_csv:
    sample_map = {s["label"]: s["id"] for s in samples}
    sample_labels = list(sample_map.keys())

    st.markdown('<div class="sec">Оберіть реальний запис сенсора або завантажте власний CSV</div>', unsafe_allow_html=True)
    selected_lbl = st.pills(
        "Профіль сенсора",
        sample_labels,
        default=sample_labels[0],
        selection_mode="single",
        label_visibility="collapsed",
    ) or sample_labels[0]

    with st.expander("Завантажити власний CSV-файл із додатку Yuwell Anytime / Glooko / Libre"):
        up_file = st.file_uploader(
            "Підтримуються CSV з роздільником кома або крапка з комою, у ммоль/л або mg/dL (крок 3, 5 або 15 хв)",
            type=["csv"],
        )

    active_analysis = None
    if up_file is not None:
        raw_text = up_file.getvalue().decode("utf-8", errors="replace")
        resp_up = api_post("/analyze/csv", {"csv_text": raw_text, "source": up_file.name})
        if resp_up is not None and resp_up.ok:
            active_analysis = resp_up.json()
        elif resp_up is not None:
            st.error(resp_up.json().get("error", "Помилка розбору CSV"))
    else:
        active_analysis = fetch_sample_analysis(sample_map[selected_lbl])

    if active_analysis:
        agp = active_analysis["agp"]
        fc = active_analysis["forecast"]
        trace = pd.DataFrame(active_analysis["trace"])
        trace["timestamp"] = pd.to_datetime(trace["timestamp"])

        delta_str = f"{fc['delta_15m_mmol']:+.2f} ммоль/л за 15 хв"
        tir_ok = agp["tir_pct"] >= 70.0
        cv_ok = agp["cv_pct"] < 36.0

        st.markdown(
            '<div class="kpis">'
            f'<div class="kpi"><small>Поточна глюкоза</small><b>{fc["glucose_now_mmol"]:.1f} ммоль/л</b>'
            f'<span class="sub">{delta_str}</span></div>'
            f'<div class="kpi"><small>Час у цільовій зоні (TIR)</small><b>{agp["tir_pct"]:.1f}%</b>'
            f'<span class="sub {"ok" if tir_ok else "warn"}">ціль &gt; 70% (норма 3.9–10.0)</span></div>'
            f'<div class="kpi"><small>Оціночний HbA1c (GMI)</small><b>{agp["gmi_pct"]:.2f}%</b>'
            f'<span class="sub {"ok" if cv_ok else "warn"}">варіабельність CV: {agp["cv_pct"]:.1f}%</span></div>'
            f'<div class="kpi"><small>Тривалість запису</small><b>{agp["days_covered"]:.1f} діб</b>'
            f'<span class="sub">{thousands(agp["n_readings"])} точок вимірювання</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        c_chart, c_card = st.columns([1.52, 1.0], gap="large")
        with c_chart:
            with st.container(border=True):
                hours_show = st.select_slider(
                    "Вікно огляду треку сенсора (останні години)",
                    options=[12, 24, 48, 72],
                    value=24,
                )
                cutoff = trace["timestamp"].max() - pd.Timedelta(hours=hours_show)
                sub_tr = trace[trace["timestamp"] >= cutoff]

                ts_now = pd.to_datetime(fc["reference_timestamp"])
                ts_30 = pd.to_datetime(fc["ts_30m"])
                ts_60 = pd.to_datetime(fc["ts_60m"])

                fig_tr = go.Figure()
                fig_tr.add_hrect(y0=3.9, y1=10.0, fillcolor="rgba(46,111,101,0.08)", line_width=0)
                fig_tr.add_hline(y=3.9, line_dash="dash", line_color=ROSE, line_width=1.2)
                fig_tr.add_hline(y=10.0, line_dash="dash", line_color=AMBER, line_width=1.2)

                fig_tr.add_trace(go.Scatter(
                    x=sub_tr["timestamp"],
                    y=sub_tr["glucose_mmol"],
                    mode="lines",
                    name="Сигнал CGM-сенсора",
                    line=dict(color=SLATE, width=2.2),
                ))

                # Confidence cone + forecast line
                cone_x = [ts_now, ts_30, ts_60, ts_60, ts_30, ts_now]
                cone_y = [
                    fc["glucose_now_mmol"],
                    fc["range_30m_mmol"]["max"],
                    fc["range_60m_mmol"]["max"],
                    fc["range_60m_mmol"]["min"],
                    fc["range_30m_mmol"]["min"],
                    fc["glucose_now_mmol"],
                ]
                fig_tr.add_trace(go.Scatter(
                    x=cone_x,
                    y=cone_y,
                    fill="toself",
                    fillcolor="rgba(46,111,101,0.18)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="90% коридор прогнозу",
                    hoverinfo="skip",
                ))
                fig_tr.add_trace(go.Scatter(
                    x=[ts_now, ts_30, ts_60],
                    y=[fc["glucose_now_mmol"], fc["pred_30m_mmol"], fc["pred_60m_mmol"]],
                    mode="lines+markers",
                    name="Прогноз ML (+30 / +60 хв)",
                    line=dict(color=SAGE, width=2.6, dash="dot"),
                    marker=dict(size=7, color=SAGE),
                ))
                fig_tr.update_layout(title="Динаміка глюкози та прогноз на 60 хвилин")
                fig_tr.update_yaxes(title="Глюкоза, ммоль/л")
                st.plotly_chart(style_fig(fig_tr, height=390), width="stretch", config={"displayModeBar": False})

        with c_card:
            render_forecast_card(fc)

# ======================================================================================
# TAB 2: INTERACTIVE MANUAL FORECAST SIMULATOR
# ======================================================================================
with tab_sim:
    if "sim_state" not in st.session_state:
        st.session_state.sim_state = dict(SIM_SCENARIOS["Нічне зниження (ризик гіпоглікемії)"])
        st.session_state.sim_ver = 0

    def apply_sim():
        ch = st.session_state.get("sim_pill")
        if ch and ch in SIM_SCENARIOS:
            st.session_state.sim_state = dict(SIM_SCENARIOS[ch])
            st.session_state.sim_ver = st.session_state.get("sim_ver", 0) + 1
            st.session_state.pop("sim_res", None)

    st.markdown('<div class="sec">Клінічні сценарії в 1 клік</div>', unsafe_allow_html=True)
    st.pills(
        "Сценарій",
        list(SIM_SCENARIOS.keys()),
        selection_mode="single",
        key="sim_pill",
        on_change=apply_sim,
        label_visibility="collapsed",
    )

    sv = st.session_state.sim_state
    sver = st.session_state.get("sim_ver", 0)

    col_s_in, col_s_out = st.columns([1.35, 1.0], gap="large")
    with col_s_in:
        with st.container(border=True):
            st.markdown('<div class="form-sec">Останні вимірювання сенсора (ммоль/л)</div>', unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)
            g_now = s1.number_input("Зараз (0 хв)", 2.0, 28.0, float(sv["glucose_now"]), step=0.1, key=f"sn_{sver}")
            g_15 = s2.number_input("15 хв тому", 2.0, 28.0, float(sv["lag_15m"]), step=0.1, key=f"s15_{sver}")
            g_30 = s3.number_input("30 хв тому", 2.0, 28.0, float(sv["lag_30m"]), step=0.1, key=f"s30_{sver}")

            s4, s5, s6, s7 = st.columns(4)
            g_45 = s4.number_input("45 хв тому", 2.0, 28.0, float(sv["lag_45m"]), step=0.1, key=f"s45_{sver}")
            g_60 = s5.number_input("60 хв тому", 2.0, 28.0, float(sv["lag_60m"]), step=0.1, key=f"s60_{sver}")
            g_90 = s6.number_input("90 хв тому", 2.0, 28.0, float(sv["lag_90m"]), step=0.1, key=f"s90_{sver}")
            g_120 = s7.number_input("120 хв тому", 2.0, 28.0, float(sv["lag_120m"]), step=0.1, key=f"s120_{sver}")

            hour_val = st.slider("Година доби", 0.0, 23.5, float(sv["hour"]), step=0.5, format="%.1f год", key=f"sh_{sver}")
            sim_btn = st.button("Розрахувати прогноз для введених точок", type="primary", width="stretch")

    sim_payload = {
        "glucose_now": g_now, "lag_15m": g_15, "lag_30m": g_30, "lag_45m": g_45,
        "lag_60m": g_60, "lag_90m": g_90, "lag_120m": g_120, "hour": hour_val,
    }
    if sim_btn or "sim_res" not in st.session_state:
        r_sim = api_post("/predict/point", sim_payload)
        if r_sim is not None and r_sim.ok:
            st.session_state.sim_res = r_sim.json()

    with col_s_out:
        if "sim_res" in st.session_state:
            render_forecast_card(st.session_state.sim_res)

# ======================================================================================
# TAB 3: AMBULATORY GLUCOSE PROFILE (AGP MODAL DAY)
# ======================================================================================
with tab_agp:
    agp_src = active_analysis["agp"] if active_analysis else eda["overall_agp"]
    st.markdown('<div class="sec-title" style="margin-top:2px">Розподіл часу в цільових діапазонах (Time in Ranges)</div>', unsafe_allow_html=True)

    segs = [
        ("Дуже низький (<3.0)", agp_src["tbr_lvl2_pct"], "#8C2D38"),
        ("Низький (3.0–3.9)", agp_src["tbr_lvl1_pct"], ROSE),
        ("Цільовий TIR (3.9–10.0)", agp_src["tir_pct"], SAGE),
        ("Підвищений (10.0–13.9)", agp_src["tar_lvl1_pct"], AMBER),
        ("Дуже високий (>13.9)", agp_src["tar_lvl2_pct"], "#9A5B25"),
    ]
    bar_divs = "".join(
        f'<div class="tir-seg" style="width:{max(0.5, val)}%;background:{col}" title="{lbl}: {val}%">'
        f'{f"{val:.0f}%" if val >= 6 else ""}</div>'
        for lbl, val, col in segs
    )
    leg_divs = "".join(
        f'<span><span class="tir-dot" style="background:{col}"></span>{lbl}: <b>{val:.1f}%</b></span>'
        for lbl, val, col in segs
    )
    st.markdown(f'<div class="tir-bar">{bar_divs}</div><div class="tir-legend">{leg_divs}</div>', unsafe_allow_html=True)

    hr_df = pd.DataFrame(agp_src["hourly_agp"])
    if not hr_df.empty:
        with st.container(border=True):
            fig_agp = go.Figure()
            fig_agp.add_hline(y=3.9, line_dash="dash", line_color=ROSE, line_width=1.2)
            fig_agp.add_hline(y=10.0, line_dash="dash", line_color=AMBER, line_width=1.2)

            fig_agp.add_trace(go.Scatter(x=hr_df["hour"], y=hr_df["p90"], mode="lines", line=dict(width=0), showlegend=False))
            fig_agp.add_trace(go.Scatter(
                x=hr_df["hour"], y=hr_df["p10"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(92,115,133,0.16)", name="10–90% перцентилі",
            ))
            fig_agp.add_trace(go.Scatter(x=hr_df["hour"], y=hr_df["p75"], mode="lines", line=dict(width=0), showlegend=False))
            fig_agp.add_trace(go.Scatter(
                x=hr_df["hour"], y=hr_df["p25"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(46,111,101,0.28)", name="25–75% інтерквартильний коридор",
            ))
            fig_agp.add_trace(go.Scatter(
                x=hr_df["hour"], y=hr_df["p50"], mode="lines+markers",
                line=dict(color=SAGE, width=2.8), marker=dict(size=5), name="Медіана (50%)",
            ))
            fig_agp.update_layout(title="Добовий профіль AGP (усереднена доба за годинами 00:00–23:00)")
            fig_agp.update_xaxes(
                tickvals=list(range(0, 24, 2)),
                ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)],
                title=None,
            )
            fig_agp.update_yaxes(title="Глюкоза, ммоль/л")
            st.plotly_chart(style_fig(fig_agp, height=400), width="stretch")

# ======================================================================================
# TAB 4: MODEL QUALITY & REPORT FIGURES
# ======================================================================================
with tab_eval:
    c30 = pd.DataFrame(comp_all["horizon_30m"]).T
    c60 = pd.DataFrame(comp_all["horizon_60m"]).T

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        with st.container(border=True):
            short_m = {
                "Інерційний бейзлайн (y_t)": "Бейзлайн (y_t)",
                "Ансамбль LightGBM + XGBoost": "Ансамбль LGBM + XGB",
            }
            df_rmse = pd.DataFrame({
                "Модель": [short_m.get(m, m) for m in c30.index],
                "Горизонт +30 хв": c30["RMSE"].values,
                "Горизонт +60 хв": c60["RMSE"].values,
            }).sort_values("Горизонт +60 хв", ascending=False).melt(id_vars="Модель", var_name="Горизонт", value_name="RMSE")
            fig_r = px.bar(
                df_rmse, x="RMSE", y="Модель", color="Горизонт", barmode="group", orientation="h",
                color_discrete_sequence=[SAGE, SLATE],
                title="Похибка RMSE на нових пацієнтах (ммоль/л)",
            )
            fig_r.update_xaxes(title=None)
            fig_r.update_yaxes(title=None)
            st.plotly_chart(style_fig(fig_r, height=380), width="stretch", config={"displayModeBar": False})

    with col_e2:
        fi = meta.get("feature_importances", {})
        if fi:
            with st.container(border=True):
                fdf = pd.DataFrame({
                    "Ознака": [FEATURE_LABELS.get(k, k) for k in fi],
                    "Важливість": list(fi.values()),
                }).sort_values("Важливість").tail(12)
                fig_fi = px.bar(
                    fdf, x="Важливість", y="Ознака", orientation="h",
                    color_discrete_sequence=[SAGE],
                    title="Топ-12 найважливіших ознак прогнозування",
                )
                fig_fi.update_xaxes(title=None)
                fig_fi.update_yaxes(title=None)
                st.plotly_chart(style_fig(fig_fi, height=380), width="stretch", config={"displayModeBar": False})

    st.markdown('<div class="sec-title">Порівняльна таблиця моделей регресії (тестові пацієнти, GroupSplit)</div>', unsafe_allow_html=True)
    merged_tbl = pd.DataFrame({
        "Модель": c30.index,
        "RMSE +30 хв": c30["RMSE"].values,
        "MAE +30 хв": c30["MAE"].values,
        "R² +30 хв": c30["R2"].values,
        "Clarke A+B +30 хв, %": c30["Clarke_AB_pct"].values,
        "RMSE +60 хв": c60["RMSE"].values,
        "MAE +60 хв": c60["MAE"].values,
        "R² +60 хв": c60["R2"].values,
        "Clarke A+B +60 хв, %": c60["Clarke_AB_pct"].values,
    })
    st.dataframe(merged_tbl, hide_index=True, width="stretch")

    with st.expander("Графіки розвідувального аналізу (EDA) та клінічної валідації зі звіту"):
        figs = [
            ("glucose_distribution.png", "Розподіл рівнів глюкози за зонами"),
            ("agp_modal_day.png", "Амбулаторний глікемічний профіль AGP"),
            ("tir_by_diabetes_type.png", " Порівняння TIR / TBR / TAR для ЦД 1 і 2 типу"),
            ("sample_patient_trace.png", "Приклад багатодобового запису сенсора"),
            ("clarke_scatter_60m.png", "Клінічна точність за зонами Кларка (+60 хв)"),
            ("hypo_roc_pr.png", "ROC-криві попередження про гіпо- та гіперглікемію"),
            ("feature_importance.png", "Важливість ознак LightGBM"),
            ("feature_correlation.png", "Кореляційна матриця ознак"),
        ]
        cols = st.columns(2)
        for i, (fn, cap) in enumerate(figs):
            fpath = os.path.join(FIG_DIR, fn)
            if os.path.exists(fpath):
                cols[i % 2].image(fpath, caption=cap.strip(), width="stretch")

# ======================================================================================
# TAB 5: SERVICE MONITORING (Redis & MongoDB)
# ======================================================================================
with tab_mon:
    m_c1, m_c2 = st.columns([3, 1], vertical_alignment="bottom")
    m_c1.markdown('<div class="sec-title" style="margin-top:2px">Стан інфраструктури та журнал запитів MongoDB</div>', unsafe_allow_html=True)
    if m_c2.button("Оновити журнал", width="stretch"):
        load_static.clear()
        st.rerun()

    live_h = api_get("/health") or health or {}
    mon_data = api_get("/monitoring/recent?limit=25") or {"total": 0, "items": []}
    items = mon_data.get("items", [])

    st.markdown(
        '<div class="kpis">'
        f'<div class="kpi"><small>Flask API</small><b>{html.escape(str(live_h.get("status", "offline")).upper())}</b><span class="sub">uptime: {live_h.get("uptime_s", 0):.0f} с</span></div>'
        f'<div class="kpi"><small>Кеш Redis</small><b>{"ОНЛАЙН" if live_h.get("redis") else "ОФЛАЙН"}</b><span class="sub">TTL 3600 с</span></div>'
        f'<div class="kpi"><small>Журнал MongoDB</small><b>{"ОНЛАЙН" if live_h.get("mongo") else "ОФЛАЙН"}</b><span class="sub">колекція requests</span></div>'
        f'<div class="kpi"><small>Записів у журналі</small><b>{mon_data.get("total", len(items))}</b><span class="sub">клінічні розрахунки</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if items:
        mdf = pd.DataFrame(items)
        keep_cols = [c for c in ["timestamp", "source", "glucose_now", "pred_30m", "pred_60m", "hypo_prob", "status", "cached", "latency_ms", "request_id"] if c in mdf.columns]
        st.dataframe(
            mdf[keep_cols].rename(columns={
                "timestamp": "Час",
                "source": "Джерело",
                "glucose_now": "Зараз, ммоль/л",
                "pred_30m": "+30 хв",
                "pred_60m": "+60 хв",
                "hypo_prob": "Ризик гіпо",
                "status": "Статус",
                "cached": "Кеш Redis",
                "latency_ms": "Затримка, мс",
                "request_id": "ID запиту",
            }),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("Журнал запитів поки порожній - відкрийте вкладку «Сенсор та CSV-аналіз» або «Симулятор прогнозу».")
