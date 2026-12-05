"""CasaLisboa — calm editorial light-theme Streamlit UI for Lisbon Short-Term Rental Valuation (zero emojis, inline SVG)."""
from __future__ import annotations

import html
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://flask-api:5000").rstrip("/")
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
FAVICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "favicon.svg")

SAGE = "#3D6B66"
SLATE = "#6B7F8E"
SAND = "#B58463"

MONTHS = {
    9: "Вересень", 10: "Жовтень", 11: "Листопад", 12: "Грудень",
    1: "Січень", 2: "Лютий", 3: "Березень", 4: "Квітень",
    5: "Травень", 6: "Червень", 7: "Липень", 8: "Серпень",
}

PROPERTY_LABELS = {
    "Entire rental unit": "Квартира в оренду цілком",
    "Private room in rental unit": "Приватна кімната у квартирі",
    "Entire home": "Будинок цілком",
    "Entire condo": "Апартаменти (кондомініум)",
    "Private room in home": "Приватна кімната в будинку",
    "Private room in guesthouse": "Кімната в гостьовому домі",
    "Room in hotel": "Готельний номер",
    "Entire villa": "Вілла цілком",
    "Entire serviced apartment": "Сервісні апартаменти",
    "Private room in bed and breakfast": "Кімната у B&B",
    "Entire loft": "Лофт цілком",
    "Private room in villa": "Кімната на віллі",
    "Entire townhouse": "Таунхаус цілком",
    "Room in boutique hotel": "Номер у бутік-готелі",
    "Private room in condo": "Кімната в кондомініумі",
    "Camper/RV": "Кемпер / будинок на колесах",
    "Boat": "Яхта / човен",
    "Entire cottage": "Котедж цілком",
    "Entire guesthouse": "Гостьовий будинок цілком",
    "Private room in hostel": "Приватна кімната в хостелі",
    "Tiny home": "Міні-будинок",
    "Private room in serviced apartment": "Кімната в сервісних апартаментах",
    "Private room in casa particular": "Кімната в приватному маєтку",
    "Private room in guest suite": "Кімната в гостьовому блоці",
    "Casa particular": "Приватний маєток",
}

AMENITY_LABELS = {
    "has_ac": "Кондиціонер",
    "has_balcony": "Балкон або тераса",
    "has_elevator": "Ліфт",
    "has_washer": "Пральна машина",
    "has_dishwasher": "Посудомийна машина",
    "has_parking": "Паркування",
    "has_pool": "Басейн",
    "has_river_view": "Вид на річку Тежу",
    "has_sea_view": "Вид на океан",
    "is_superhost": "Статус Суперхоста",
}

PRESETS = {
    "Сімейна квартира · Arroios": {
        "accommodates": 4, "bedrooms": 2, "beds": 3, "bathrooms": 1.0,
        "room_type": "Ціле житло", "property_type": "Entire rental unit",
        "neighbourhood": "Arroios", "month": 10, "nights": 5, "rating": 4.75, "reviews": 38,
        "flags": ["has_ac", "has_elevator", "has_washer", "has_dishwasher"],
        "asking": 125,
    },
    "Історичний центр · Santa Maria Maior": {
        "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.5,
        "room_type": "Ціле житло", "property_type": "Entire rental unit",
        "neighbourhood": "Santa Maria Maior", "month": 9, "nights": 4, "rating": 4.85, "reviews": 74,
        "flags": ["has_ac", "has_balcony", "has_washer", "has_river_view", "is_superhost"],
        "asking": 185,
    },
    "Вілла біля океану · Cascais": {
        "accommodates": 8, "bedrooms": 4, "beds": 5, "bathrooms": 3.0,
        "room_type": "Ціле житло", "property_type": "Entire villa",
        "neighbourhood": "Cascais e Estoril", "month": 8, "nights": 7, "rating": 4.95, "reviews": 46,
        "flags": ["has_ac", "has_pool", "has_parking", "has_sea_view", "has_dishwasher", "has_washer", "is_superhost"],
        "asking": 390,
    },
    "Кімната для подорожі · Penha de França": {
        "accommodates": 2, "bedrooms": 1, "beds": 1, "bathrooms": 1.0,
        "room_type": "Приватна кімната", "property_type": "Private room in rental unit",
        "neighbourhood": "Penha de França", "month": 11, "nights": 3, "rating": 4.65, "reviews": 22,
        "flags": ["has_washer"],
        "asking": 48,
    },
}

st.set_page_config(
    page_title="CasaLisboa — Оцінка оренди в Лісабоні",
    page_icon=FAVICON_PATH if os.path.exists(FAVICON_PATH) else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# Calm inline SVG icons (zero OS emojis)
# --------------------------------------------------------------------------------------
SVG_LOGO = (
    '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="28" height="28" rx="7" fill="#3D6B66"/>'
    '<path d="M6.5 14.2L14 8L21.5 14.2V21.5H16.5V16.8H11.5V21.5H6.5V14.2Z" stroke="#F7F7F5" stroke-width="1.9" stroke-linejoin="round"/>'
    '</svg>'
)

SVG_CHECK = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>'
)

SVG_SCALE = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/>'
    '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)

SVG_PIN = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#3D6B66" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/>'
    '<circle cx="12" cy="10" r="3"/></svg>'
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif !important; }
[data-testid="stHeader"] { background: rgba(247,247,245,0.88); backdrop-filter: blur(8px); }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1260px; }
.stApp { background: #F7F7F5; color: #1C1917; }
section[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #E7E5E0; }
h1, h2, h3, h4 { color: #1C1917; letter-spacing: -0.015em; font-weight: 700; }

/* Calm solid primary button */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: #3D6B66 !important;
    border: 1px solid #325955 !important;
    font-weight: 600 !important;
    letter-spacing: .01em;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(28,25,23,0.08);
    transition: background .15s ease;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background: #325955 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 1px solid #E7E5E0; }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; font-weight: 600; color: #78716C; font-size: .91rem; }
.stTabs [aria-selected="true"] { color: #1C1917 !important; }

/* Calm editorial Hero */
.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; flex-wrap:wrap;
        padding: 24px 28px; border-radius: 16px; margin-bottom: 16px;
        background: #FFFFFF; border: 1px solid #E7E5E0;
        box-shadow: 0 1px 3px rgba(28,25,23,0.03); }
.hero-eyebrow { font-size: .71rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #3D6B66; }
.hero-title { font-size: 1.95rem; font-weight: 700; color: #1C1917; line-height: 1.16; margin: 6px 0 8px; }
.hero-title span { color: #3D6B66; }
.hero-sub { color: #57534E; font-size: .93rem; max-width: 620px; margin: 0; line-height: 1.55; }
.hero-stats { display:flex; gap: 28px; padding-left: 16px; border-left: 1px solid #ECEAE5; }
@media (max-width: 780px) { .hero-stats { border-left: 0; padding-left: 0; } }
.hero-stat b { display:block; font-size: 1.38rem; color:#1C1917; font-weight: 700; }
.hero-stat small { color:#78716C; font-size: .75rem; }

/* Labels */
.sec { font-size: .72rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #78716C; margin: 6px 0 8px; }
.sec-title { font-size: 1.1rem; font-weight: 700; color: #1C1917; margin: 18px 0 10px; }
.form-sec { font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color:#3D6B66; margin: 4px 0 8px; }

/* Symmetric 4-column KPI strip */
.kpis { display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px; }
@media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi { padding: 16px 18px; border-radius: 14px; background: #FFFFFF; border: 1px solid #E7E5E0; min-width: 0; }
.kpi small { display:block; font-size: .71rem; font-weight: 600; color:#78716C; letter-spacing: .04em; text-transform: uppercase;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi b { display:block; font-size: 1.42rem; color:#1C1917; font-weight: 700; margin-top: 6px; }
.kpi span.sub { display:block; font-size: .77rem; color:#6B7F8E; margin-top: 2px; }

/* Live Valuation Sheet (Right Panel) */
.val-sheet { padding: 24px 24px 20px; border-radius: 16px; background: #FFFFFF; border: 1px solid #DCD9D2;
             box-shadow: 0 4px 20px rgba(28,25,23,0.04); }
.val-loc { display:inline-flex; align-items:center; gap: 6px; font-size: .78rem; font-weight: 600; color:#3D6B66;
           background: #EEF4F2; padding: 4px 10px; border-radius: 999px; margin-bottom: 14px; }
.val-lbl { font-size: .73rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color:#78716C; }
.val-price { font-size: 2.55rem; font-weight: 700; color:#1C1917; line-height: 1.08; margin: 4px 0 4px; letter-spacing: -0.02em; }
.val-price small { font-size: 1rem; font-weight: 500; color:#78716C; }
.val-trip { font-size: .88rem; color:#57534E; margin-bottom: 18px; padding-bottom: 16px; border-bottom: 1px solid #EFEDE8; }
.val-trip b { color:#1C1917; }

/* Visual interval bar */
.rng-head { display:flex; justify-content:space-between; font-size: .78rem; color:#57534E; margin-bottom: 7px; }
.rng-track { position:relative; height: 10px; border-radius: 999px; background: #F0EFEA; margin: 10px 0 6px; }
.rng-band { position:absolute; top:0; bottom:0; border-radius: 999px; background: #CBE0DC; border: 1px solid #9DC2BC; }
.rng-mid { position:absolute; top:-3px; width: 4px; height: 16px; border-radius: 2px; background: #3D6B66; transform: translateX(-50%); }
.rng-ask { position:absolute; top:-4px; width: 10px; height: 18px; border-radius: 999px; background: #B58463;
           border: 2px solid #FFFFFF; box-shadow: 0 1px 3px rgba(0,0,0,0.2); transform: translateX(-50%); }
.rng-ends { display:flex; justify-content:space-between; font-size: .75rem; color:#78716C; font-weight: 500; }

/* Verdict box */
.verdict-box { margin-top: 16px; padding: 12px 14px; border-radius: 11px; display:flex; align-items:flex-start; gap: 10px; font-size: .84rem; line-height: 1.4; }
.verdict-fair { background: #EEF4F2; color: #264743; border: 1px solid #D3E4E0; }
.verdict-good { background: #F1F5F9; color: #334155; border: 1px solid #DCE4EC; }
.verdict-high { background: #F9F3EB; color: #7C522D; border: 1px solid #DFCCB6; }

.val-meta { margin-top: 16px; padding-top: 12px; border-top: 1px solid #EFEDE8; display:grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: .76rem; color:#78716C; }
.val-meta b { color:#44403C; font-weight: 600; }

/* Sidebar */
.brand-row { display:flex; align-items:center; gap: 10px; margin-bottom: 4px; }
.brand { font-size: 1.18rem; font-weight: 700; color:#1C1917; letter-spacing: -0.02em; }
.brand-sub { color:#78716C; font-size: .78rem; margin-bottom: 14px; }
.status { display:inline-flex; align-items:center; gap: 8px; font-size: .77rem; font-weight: 600; color:#2F5550;
          background: #EEF4F2; border: 1px solid #D3E4E0; padding: 5px 11px; border-radius: 999px; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #3D6B66; }
.mgrid { display:grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
.mcell { background: #FAF9F7; border: 1px solid #E7E5E0; border-radius: 11px; padding: 10px 12px; }
.mcell small { display:block; color:#78716C; font-size: .69rem; font-weight: 600; }
.mcell b { color:#1C1917; font-size: 1.02rem; font-weight: 700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# API helpers
# --------------------------------------------------------------------------------------
def api_get(path: str, **params):
    for base in [API_URL, "http://localhost:5000"]:
        try:
            r = requests.get(f"{base}{path}", params=params, timeout=6)
            if r.ok:
                return r.json()
        except Exception:
            continue
    return None


def api_post(path: str, payload: dict):
    for base in [API_URL, "http://localhost:5000"]:
        try:
            return requests.post(f"{base}{path}", json=payload, timeout=10)
        except Exception:
            continue
    return None


@st.cache_data(ttl=180, show_spinner=False)
def load_static():
    return api_get("/metadata"), api_get("/stats/summary")


def money(value: float | int) -> str:
    return f"{value:,.0f}".replace(",", " ")


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=12, r=12, t=52, b=14),
        font=dict(family="Inter, sans-serif", color="#44403C"),
        title=dict(font=dict(size=14, color="#1C1917"), x=0.01, xanchor="left", y=0.96, yanchor="top"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=None),
    )
    fig.update_xaxes(gridcolor="#F2F0EC", linecolor="#E7E5E0", zeroline=False)
    fig.update_yaxes(gridcolor="#F2F0EC", linecolor="#E7E5E0", zeroline=False)
    return fig


health_info = api_get("/health")
if not health_info or not health_info.get("model_loaded"):
    st.error("Сервіс оцінки ціни недоступний або модель ще не завантажена.")
    st.stop()

meta_info, summary_info = load_static()
eda = summary_info["eda"]
model_summary = summary_info["model"]
champ_metrics = model_summary["test"].get(model_summary["best_model"], {})

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand-row">{SVG_LOGO}<span class="brand">CasaLisboa</span></div>'
        '<div class="brand-sub">Аналітика оренди житла в Лісабоні</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<span class="status"><span class="dot"></span>Сервіс онлайн · Redis {"активний" if health_info.get("redis") else "вимк."}</span>',
        unsafe_allow_html=True,
    )
    if champ_metrics:
        st.markdown('<div class="sec" style="margin-top:20px">Точність моделі · тест</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="mgrid">'
            f'<div class="mcell"><small>MedAPE</small><b>{champ_metrics.get("MedAPE", 0):.1f}%</b></div>'
            f'<div class="mcell"><small>MAE</small><b>{champ_metrics.get("MAE", 0):.1f} EUR</b></div>'
            f'<div class="mcell"><small>R² (log)</small><b>{champ_metrics.get("R2_log", 0):.3f}</b></div>'
            f'<div class="mcell"><small>У межах 20%</small><b>{champ_metrics.get("within_20", 0):.1f}%</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )
    st.markdown('<div class="sec" style="margin-top:20px">Про модель</div>', unsafe_allow_html=True)
    st.caption(
        "Ансамбль градієнтного бустингу XGBoost + LightGBM з оцінкою 90% конформного інтервалу "
        "та валідацією GroupSplit за хостами."
    )
    st.divider()
    st.caption("Проєкт 1 · Гупалюк Ольга, ФеІ-46")

# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
st.markdown(
    '<div class="hero">'
    "<div>"
    '<div class="hero-eyebrow">Ринок короткострокової оренди · Inside Airbnb</div>'
    '<div class="hero-title">Оцінка вартості <span>житла в Лісабоні</span></div>'
    '<p class="hero-sub">Розрахунок справедливої ціни за ніч, 90% ринкового коридору та перевірка адекватності ціни в оголошенні на основі локації, сезонності та зручностей.</p>'
    "</div>"
    '<div class="hero-stats">'
    f'<div class="hero-stat"><b>{money(eda["rows"])}</b><small>оголошень</small></div>'
    f'<div class="hero-stat"><b>{eda["price"]["50%"]:.0f} EUR</b><small>медіана / ніч</small></div>'
    f'<div class="hero-stat"><b>{eda["neighbourhoods"]}</b><small>районів</small></div>'
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

tab_est, tab_eda_ui, tab_mod_ui, tab_mon_ui = st.tabs([
    "Калькулятор оренди",
    "Ринок та райони",
    "Якість моделей",
    "Моніторинг сервісу",
])

# ======================================================================================
# TAB 1: LIVE VALUATION CALCULATOR
# ======================================================================================
with tab_est:
    if "apt_state" not in st.session_state:
        st.session_state.apt_state = dict(PRESETS["Сімейна квартира · Arroios"])
        st.session_state.apt_version = 0

    def apply_apt_preset():
        ch = st.session_state.get("apt_pill")
        if ch and ch in PRESETS:
            st.session_state.apt_state = dict(PRESETS[ch])
            st.session_state.apt_version = st.session_state.get("apt_version", 0) + 1
            st.session_state.pop("apt_quote", None)

    st.markdown('<div class="sec">Готові приклади об\'єктів</div>', unsafe_allow_html=True)
    st.pills(
        "Приклад",
        list(PRESETS.keys()),
        selection_mode="single",
        key="apt_pill",
        on_change=apply_apt_preset,
        label_visibility="collapsed",
    )

    ap = st.session_state.apt_state
    ver = st.session_state.get("apt_version", 0)
    neighbourhoods = meta_info["neighbourhoods"]
    nb_default = ap["neighbourhood"] if ap["neighbourhood"] in neighbourhoods else "Arroios"
    rt_default = ap["room_type"] if ap["room_type"] in meta_info["room_types"] else meta_info["room_types"][0]
    pt_default = ap["property_type"] if ap["property_type"] in meta_info["property_types"] else meta_info["property_types"][0]

    col_form, col_res = st.columns([1.42, 1.0], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown('<div class="form-sec">Місткість та планування</div>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            accommodates = c1.number_input("Гостей", 1, 16, int(ap["accommodates"]), key=f"acc_{ver}")
            bedrooms = c2.number_input("Спалень", 0, 20, int(ap["bedrooms"]), key=f"bedr_{ver}")
            beds = c3.number_input("Ліжок", 0, 20, int(ap["beds"]), key=f"beds_{ver}")
            bathrooms = c4.number_input("Ванних кімнат", 0.0, 10.0, float(ap["bathrooms"]), step=0.5, key=f"bath_{ver}")

            st.markdown('<div class="form-sec" style="margin-top:10px">Локація та тип нерухомості</div>', unsafe_allow_html=True)
            c5, c6, c7 = st.columns([1, 1.25, 1.25])
            room_type = c5.selectbox("Тип розміщення", meta_info["room_types"], index=meta_info["room_types"].index(rt_default), key=f"rt_{ver}")
            property_type = c6.selectbox(
                "Вид об'єкта",
                meta_info["property_types"],
                index=meta_info["property_types"].index(pt_default),
                format_func=lambda k: PROPERTY_LABELS.get(k, k),
                key=f"pt_{ver}",
            )
            neighbourhood = c7.selectbox("Район / муніципалітет", neighbourhoods, index=neighbourhoods.index(nb_default), key=f"nb_{ver}")

            st.markdown('<div class="form-sec" style="margin-top:10px">Сезон, репутація та ціна оголошення</div>', unsafe_allow_html=True)
            c8, c9, c10, c11 = st.columns(4)
            m_keys = list(MONTHS.keys())
            month = c8.selectbox("Місяць заїзду", m_keys, index=m_keys.index(int(ap["month"])), format_func=MONTHS.get, key=f"mo_{ver}")
            stay_nights = c9.number_input("Ночей перебування", 1, 30, int(ap.get("nights", 5)), key=f"ni_{ver}")
            rating = c10.number_input("Рейтинг (1–5)", 1.0, 5.0, float(ap["rating"]), step=0.05, key=f"rat_{ver}")
            reviews = c11.number_input("Відгуків", 0, 2000, int(ap["reviews"]), step=5, key=f"rev_{ver}")

            st.markdown('<div class="form-sec" style="margin-top:10px">Зручності</div>', unsafe_allow_html=True)
            selected_amenities = st.pills(
                "Зручності",
                options=list(AMENITY_LABELS.keys()),
                default=[k for k in ap.get("flags", []) if k in AMENITY_LABELS],
                selection_mode="multi",
                format_func=lambda k: AMENITY_LABELS[k],
                key=f"am_{ver}",
                label_visibility="collapsed",
            ) or []

            asking = st.number_input(
                "Ціна в оголошенні для перевірки, EUR / ніч (0 — не перевіряти)",
                min_value=0, max_value=5000, value=int(ap.get("asking", 0)), step=5, key=f"ask_{ver}",
            )

            calc_btn = st.button("Розрахувати ринкову вартість", type="primary", use_container_width=True)

    payload = {
        "accommodates": int(accommodates),
        "bedrooms": int(bedrooms),
        "beds": int(beds),
        "bathrooms": float(bathrooms),
        "room_type": room_type,
        "property_type": property_type,
        "neighbourhood": neighbourhood,
        "checkin_month": int(month),
        "review_scores_rating": float(rating),
        "number_of_reviews": int(reviews),
        **{k: (1 if k in selected_amenities else 0) for k in AMENITY_LABELS},
    }
    if asking > 0:
        payload["asking_price_eur"] = int(asking)

    if calc_btn or "apt_quote" not in st.session_state:
        resp = api_post("/predict/price", payload)
        if resp is not None and resp.ok:
            st.session_state.apt_quote = resp.json()
        elif resp is not None:
            st.error(resp.json().get("error", "Помилка сервісу оцінки"))

    q = st.session_state.get("apt_quote")
    with col_res:
        if q:
            pred_eur = int(q["predicted_price_eur"])
            low_eur = int(q["price_range_eur"]["min"])
            high_eur = int(q["price_range_eur"]["max"])
            total_stay = pred_eur * int(stay_nights)

            # Compute positions on visual scale
            scale_min = max(10, int(min(low_eur, asking if asking > 0 else low_eur) * 0.8))
            scale_max = int(max(high_eur, asking if asking > 0 else high_eur) * 1.15)
            span = max(1, scale_max - scale_min)
            b_left = round(100 * (low_eur - scale_min) / span, 1)
            b_width = max(4.0, round(100 * (high_eur - low_eur) / span, 1))
            mid_pos = round(100 * (pred_eur - scale_min) / span, 1)

            ask_marker = ""
            verdict_html = ""
            verdict = q.get("asking_verdict")
            if asking > 0 and verdict:
                ask_pos = max(2.0, min(98.0, round(100 * (asking - scale_min) / span, 1)))
                ask_marker = f'<div class="rng-ask" style="left:{ask_pos}%" title="Заявлена ціна: {asking} EUR"></div>'
                if verdict == "у межах діапазону":
                    v_cls, v_ic = "verdict-box verdict-fair", SVG_CHECK
                    v_msg = f"Заявлена ціна <b>{money(asking)} EUR</b> відповідає ринковому коридору для цього району."
                elif verdict == "занижена":
                    v_cls, v_ic = "verdict-box verdict-good", SVG_CHECK
                    v_msg = f"Заявлена ціна <b>{money(asking)} EUR</b> нижча за ринковий діапазон — вигідна пропозиція."
                else:
                    v_cls, v_ic = "verdict-box verdict-high", SVG_SCALE
                    v_msg = f"Заявлена ціна <b>{money(asking)} EUR</b> перевищує верхню межу 90% ринкового коридору."
                verdict_html = f'<div class="{v_cls}">{v_ic}<div>{v_msg}</div></div>'

            st.markdown(
                '<div class="val-sheet">'
                f'<div class="val-loc">{SVG_PIN}<span>{html.escape(neighbourhood)} · {html.escape(q.get("municipality", ""))}</span></div>'
                '<div class="val-lbl">Справедлива ринкова оцінка</div>'
                f'<div class="val-price">{money(pred_eur)} EUR <small>/ ніч</small></div>'
                f'<div class="val-trip">Орієнтовний бюджет на {int(stay_nights)} ночей: <b>{money(total_stay)} EUR</b></div>'
                '<div class="rng-head">'
                f'<span>Довірчий коридор ({q["range_nominal_pct"]}%)</span>'
                f'<span><b>{money(low_eur)} – {money(high_eur)} EUR</b></span>'
                "</div>"
                '<div class="rng-track">'
                f'<div class="rng-band" style="left:{b_left}%;width:{b_width}%"></div>'
                f'<div class="rng-mid" style="left:{mid_pos}%"></div>'
                f"{ask_marker}"
                "</div>"
                f'<div class="rng-ends"><span>Мін: {money(low_eur)} EUR</span><span>Оцінка: {money(pred_eur)} EUR</span><span>Макс: {money(high_eur)} EUR</span></div>'
                f"{verdict_html}"
                '<div class="val-meta">'
                f'<div>Покриття на тесті: <b>{q["range_test_coverage_pct"]}%</b></div>'
                f'<div>Відповідь: <b>{q["latency_ms"]} мс{" (кеш)" if q.get("cached") else ""}</b></div>'
                f'<div>Місяць: <b>{MONTHS.get(int(month), "")}</b></div>'
                f'<div>Зручностей: <b>{len(selected_amenities)}</b></div>'
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )

# ======================================================================================
# TAB 2: MARKET & NEIGHBOURHOODS (EDA)
# ======================================================================================
with tab_eda_ui:
    st.markdown(
        '<div class="kpis">'
        f'<div class="kpi"><small>Активних оголошень</small><b>{money(eda["rows"])}</b><span class="sub">знімок {meta_info.get("snapshot", "")}</span></div>'
        f'<div class="kpi"><small>Унікальних хостів</small><b>{money(eda["hosts"])}</b><span class="sub">орендодавців у базі</span></div>'
        f'<div class="kpi"><small>Медіанна ціна</small><b>{eda["price"]["50%"]:.0f} EUR</b><span class="sub">IQR: {eda["price"]["25%"]:.0f}–{eda["price"]["75%"]:.0f} EUR</span></div>'
        f'<div class="kpi"><small>Географія</small><b>{eda["neighbourhoods"]}</b><span class="sub">районів Великого Лісабона</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        nb_df = pd.DataFrame(eda["neighbourhood_top"]).iloc[::-1]
        fig_nb = go.Figure(go.Bar(
            x=nb_df["median"],
            y=nb_df["name"],
            orientation="h",
            marker_color=SAGE,
            customdata=nb_df["n"],
            hovertemplate="%{y}: %{x:.0f} EUR (оголошень: %{customdata})<extra></extra>",
        ))
        fig_nb.update_layout(title="Найдорожчі райони за медіанною ціною (від 100 оголошень)")
        fig_nb.update_xaxes(title="Медіанна ціна за ніч, EUR")
        st.plotly_chart(style_fig(fig_nb, height=400), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="sec-title">Структура за типом житла</div>', unsafe_allow_html=True)
        rt_df = pd.DataFrame(eda["room_types"]).rename(columns={"name": "Тип житла", "n": "Оголошень", "median": "Медіана, EUR"})
        st.dataframe(rt_df, hide_index=True, use_container_width=True)
    with right:
        st.markdown('<div class="sec-title">Вплив зручностей на медіанну ціну</div>', unsafe_allow_html=True)
        am_df = pd.DataFrame(eda["amenities"])[["feature", "share_pct", "median_yes", "median_no"]].round(1).rename(
            columns={"feature": "Зручність", "share_pct": "Частка, %", "median_yes": "Є, EUR", "median_no": "Немає, EUR"}
        )
        st.dataframe(am_df, hide_index=True, use_container_width=True)

    with st.expander("Графіки розвідувального аналізу (EDA) зі звіту"):
        figs_eda = [
            ("price_map.png", "Просторова карта цін оренди"),
            ("price_by_neighbourhood.png", "Розподіл цін за районами"),
            ("price_distribution.png", "Гістограма розподілу цін"),
            ("price_by_room_type.png", "Ціни за типом житла"),
            ("price_by_guests.png", "Залежність ціни від місткості"),
            ("correlation.png", "Кореляційна матриця ознак"),
        ]
        cols = st.columns(2)
        for i, (fn, cap) in enumerate(figs_eda):
            p = os.path.join(FIG_DIR, fn)
            if os.path.exists(p):
                cols[i % 2].image(p, caption=cap, use_container_width=True)

# ======================================================================================
# TAB 3: MODEL QUALITY
# ======================================================================================
with tab_mod_ui:
    frame = pd.DataFrame(model_summary["test"]).T[["MAE", "MAPE", "MedAPE", "R2", "R2_log", "within_20"]].sort_values("MAPE")
    with st.container(border=True):
        long_m = frame[["MAE", "MAPE", "MedAPE"]].reset_index().melt(id_vars="index", var_name="Метрика", value_name="Похибка")
        fig_cmp = px.bar(
            long_m, x="index", y="Похибка", color="Метрика", barmode="group",
            title="Порівняння похибок моделей на тестовій вибірці (менше значення = вища точність)",
            color_discrete_sequence=[SAGE, SLATE, SAND],
        )
        fig_cmp.update_xaxes(title=None)
        fig_cmp.update_yaxes(title=None)
        st.plotly_chart(style_fig(fig_cmp, height=380), use_container_width=True)

    st.markdown('<div class="sec-title">Метрики якості на відкладеному тесті (GroupSplit за хостами)</div>', unsafe_allow_html=True)
    st.dataframe(
        frame.round(3).reset_index().rename(columns={
            "index": "Модель", "MAE": "MAE, EUR", "MAPE": "MAPE, %",
            "MedAPE": "MedAPE, %", "R2": "R²", "R2_log": "R² (log)", "within_20": "У межах 20%, %",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown('<div class="sec-title">Аналіз похибки за ціновими сегментами</div>', unsafe_allow_html=True)
    seg_df = pd.DataFrame(model_summary["segments"])[["segment", "n", "MAE", "MAPE", "MedAPE"]].round(1).rename(
        columns={"segment": "Ціновий сегмент", "n": "Оголошень", "MAE": "MAE, EUR", "MAPE": "MAPE, %", "MedAPE": "MedAPE, %"}
    )
    st.dataframe(seg_df, hide_index=True, use_container_width=True)

    with st.expander("Графіки діагностики моделей зі звіту"):
        figs_mod = [
            ("model_comparison.png", "Порівняння моделей"),
            ("pred_vs_actual.png", "Прогноз проти фактичної ціни"),
            ("feature_importance.png", "Важливість ознак ансамблю"),
            ("error_distribution.png", "Розподіл відносних похибок"),
        ]
        cols = st.columns(2)
        for i, (fn, cap) in enumerate(figs_mod):
            p = os.path.join(FIG_DIR, fn)
            if os.path.exists(p):
                cols[i % 2].image(p, caption=cap, use_container_width=True)

# ======================================================================================
# TAB 4: MONITORING
# ======================================================================================
with tab_mon_ui:
    h1, h2 = st.columns([3, 1])
    h1.markdown('<div class="sec-title" style="margin-top:4px">Стан інфраструктури та журнал MongoDB</div>', unsafe_allow_html=True)
    if h2.button("Оновити журнал", use_container_width=True):
        st.rerun()

    st.markdown(
        '<div class="kpis">'
        f'<div class="kpi"><small>Flask API</small><b>{html.escape(str(health_info["status"]).upper())}</b><span class="sub">v{html.escape(str(health_info.get("version", "1.0")))}</span></div>'
        f'<div class="kpi"><small>Кеш Redis</small><b>{"ОНЛАЙН" if health_info.get("redis") else "ОФЛАЙН"}</b><span class="sub">TTL 3600 с</span></div>'
        f'<div class="kpi"><small>Журнал MongoDB</small><b>{"ОНЛАЙН" if health_info.get("mongo") else "ОФЛАЙН"}</b><span class="sub">колекція requests</span></div>'
        f'<div class="kpi"><small>Час роботи</small><b>{health_info.get("uptime_s", 0):.0f} с</b><span class="sub">uptime контейнера</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    rec_log = api_get("/monitoring/recent")
    if rec_log and rec_log.get("items"):
        lf = pd.DataFrame(rec_log["items"])
        lf["Район"] = lf["payload"].map(lambda p: p.get("neighbourhood"))
        lf["Гостей"] = lf["payload"].map(lambda p: p.get("accommodates"))
        st.dataframe(
            lf[["ts", "Район", "Гостей", "predicted_price_eur", "cached", "latency_ms", "request_id"]].rename(columns={
                "ts": "Час", "predicted_price_eur": "Оцінка, EUR", "cached": "Кеш Redis",
                "latency_ms": "Затримка, мс", "request_id": "ID запиту",
            }),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Записів у журналі поки немає — виконайте оцінку у вкладці «Калькулятор оренди».")
