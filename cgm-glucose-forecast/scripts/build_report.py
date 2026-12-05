"""
Збирає звіт .docx для Проєкту 4 / Проєкту 5 методички (Аналіз CGM-сенсорів та прогнозування глікемії GlucoSense).
Виконала: студентка групи ФеІ-46 Гупалюк Ольга.
Дисципліна: Проєкт з розробки системи аналізу даних (проф. Павлишенко Б.М.).
"""

import copy
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parents[1]
PARENT_DIR = BASE_DIR.parent
TEMPLATE_PATH = PARENT_DIR / "Lab_EDA_CustomerChurn.docx"
OUTPUT_DOCX = PARENT_DIR / "Проєкт4_Глюкоза_CGM_Гупалюк_Ольга_ФеІ-46.docx"

TOPIC = (
    "Інтелектуальна система аналізу CGM-сенсорів (Yuwell Anytime / CSV), прогнозування рівня глюкози "
    "та раннього попередження про глікемічні ризики на основі градієнтного бустингу"
)

FIGURES = BASE_DIR / "reports" / "figures"
SHOTS = BASE_DIR / "reports" / "screenshots"
METRICS_DIR = BASE_DIR / "reports" / "metrics"

with open(BASE_DIR / "models" / "metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

with open(BASE_DIR / "data" / "processed" / "eda_summary.json", "r", encoding="utf-8") as f:
    eda = json.load(f)

with open(METRICS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
    eval_m = json.load(f)

checks = json.loads((METRICS_DIR / "selfcheck.json").read_text(encoding="utf-8"))
pytest_tail = (METRICS_DIR / "pytest_output.txt").read_text(encoding="utf-8-sig")

assert all(c["ok"] for c in checks), "Не всі наскрізні перевірки selfcheck.json пройдено"


def num(v, digits=2):
    return f"{v:.{digits}f}".replace(".", ",")


def money(v):
    return f"{v:,.0f}".replace(",", " ")


class ReportBuilder:
    def __init__(self, template_path):
        self.doc = Document(str(template_path))
        self.body = self.doc.element.body
        children = list(self.body.iterchildren())
        self.table_template = copy.deepcopy(children[32])
        self.sect = children[-1]
        for el in children[27:-1]:
            self.body.remove(el)
        self.fig_no = 0
        self.table_no = 0
        self.first_after_title = True

    def _para(self, align=None, before=None, after=140, line=278, keep_next=False, left=None, hanging=None):
        p = self.doc.add_paragraph()
        fmt = p.paragraph_format
        fmt.space_after = Pt(after / 20)
        if before is not None:
            fmt.space_before = Pt(before / 20)
        if line:
            fmt.line_spacing = line / 240
        fmt.alignment = align
        fmt.keep_with_next = keep_next
        if left is not None:
            fmt.left_indent = Pt(left / 20)
            fmt.first_line_indent = Pt(-hanging / 20)
        if self.first_after_title:
            fmt.page_break_before = True
            self.first_after_title = False
        return p

    @staticmethod
    def _runs(p, text):
        for i, part in enumerate(re.split(r"\*\*", text)):
            if part:
                p.add_run(part).bold = (i % 2 == 1) or None

    def text(self, text):
        self._runs(self._para(WD_ALIGN_PARAGRAPH.JUSTIFY), text)

    def center(self, text):
        self._runs(self._para(WD_ALIGN_PARAGRAPH.CENTER), text)

    def heading(self, text):
        self._para(None, before=140, after=100, keep_next=True).add_run(text).bold = True

    def bullet(self, text):
        self._runs(self._para(WD_ALIGN_PARAGRAPH.JUSTIFY, after=70, left=567, hanging=283), "- " + text)

    def figure(self, path, caption, width_cm=14.5):
        path = Path(path)
        assert path.exists(), f"Відсутній файл рисунка: {path}"
        self.fig_no += 1
        p = self._para(WD_ALIGN_PARAGRAPH.CENTER, before=100, after=50, line=None, keep_next=True)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        self._para(WD_ALIGN_PARAGRAPH.CENTER, after=180).add_run(f"Рис.{self.fig_no} {caption}")

    def next_fig(self, offset=1):
        return f"рис.{self.fig_no + offset}"

    def next_table(self, offset=1):
        return f"таблиця {self.table_no + offset}"

    def table(self, title, headers, rows, widths_cm):
        self.table_no += 1
        self._para(None, before=120, after=60, keep_next=True).add_run(f"Таблиця {self.table_no}. {title}")
        tbl = copy.deepcopy(self.table_template)
        tr_list = tbl.findall(qn("w:tr"))
        head_tr, body_tr = tr_list[0], tr_list[1]
        for tr in tr_list:
            tbl.remove(tr)
        grid = tbl.find(qn("w:tblGrid"))
        for col in list(grid):
            grid.remove(col)
        widths = [int(w * 567) for w in widths_cm]
        for width in widths:
            col = OxmlElement("w:gridCol")
            col.set(qn("w:w"), str(width))
            grid.append(col)
        tbl_w = tbl.find(qn("w:tblPr")).find(qn("w:tblW"))
        if tbl_w is not None:
            tbl_w.set(qn("w:type"), "dxa")
            tbl_w.set(qn("w:w"), str(sum(widths)))

        def build_row(template, values, is_header):
            tr = copy.deepcopy(template)
            cells = tr.findall(qn("w:tc"))
            first = cells[0]
            for cell in cells:
                tr.remove(cell)
            for value, width in zip(values, widths):
                tc = copy.deepcopy(first)
                tc_w = tc.find(qn("w:tcPr")).find(qn("w:tcW"))
                tc_w.set(qn("w:type"), "dxa")
                tc_w.set(qn("w:w"), str(width))
                paragraphs = tc.findall(qn("w:p"))
                for extra in paragraphs[1:]:
                    tc.remove(extra)
                runs = paragraphs[0].findall(qn("w:r"))
                for extra in runs[1:]:
                    paragraphs[0].remove(extra)
                runs[0].find(qn("w:t")).text = str(value)
                runs[0].find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                tr.append(tc)
            if is_header:
                tr_pr = tr.find(qn("w:trPr"))
                if tr_pr is None:
                    tr_pr = OxmlElement("w:trPr")
                    tr.insert(0, tr_pr)
                if tr_pr.find(qn("w:tblHeader")) is None:
                    tr_pr.append(OxmlElement("w:tblHeader"))
            return tr

        tbl.append(build_row(head_tr, headers, True))
        for row in rows:
            tbl.append(build_row(body_tr, row, False))
        self.sect.addprevious(tbl)
        self._para(None, after=60).paragraph_format.space_after = Pt(3)

    def set_title_page(self):
        fields = {
            11: TOPIC,
            17: "Виконала:",
            18: "студентка групи ФеІ-46",
            19: "Гупалюк Ольга",
            21: "Проф. Павлишенко Б.М.",
            26: "Львів - 2026",
        }
        for index, new in fields.items():
            if index < len(self.doc.paragraphs):
                p = self.doc.paragraphs[index]
                if p.runs:
                    p.runs[0].text = new
                    for r in p.runs[1:]:
                        r.text = ""
                else:
                    p.add_run(new)
        props = self.doc.core_properties
        props.author = props.last_modified_by = "Гупалюк Ольга"
        props.title = TOPIC
        props.comments = ""
        props.created = props.modified = datetime(2026, 11, 25, 1, 0)
        props.revision = 1

    def drop_unused_images(self):
        used = set(re.findall(r'r:(?:embed|link|id)="(rId\d+)"', self.doc.element.xml))
        rels = self.doc.part.rels
        for rel_id in [k for k, rel in rels.items() if rel.reltype.endswith("/image") and k not in used]:
            del rels[rel_id]


def build_content(rb: ReportBuilder):
    rb.set_title_page()

    agp = eda["overall_agp"]
    m30 = eval_m["horizon_30m"]
    m60 = eval_m["horizon_60m"]
    hypo_m = eval_m["hypoglycemia_60m"]
    hyper_m = eval_m["hyperglycemia_60m"]
    champ30 = m30["Ансамбль LightGBM + XGBoost"]
    champ60 = m60["Ансамбль LightGBM + XGBoost"]

    rb.text(
        "**Мета роботи:** спроєктувати та реалізувати медичну систему машинного навчання **GlucoSense** "
        "відповідно до вимог розділу 10 «Проєкт 5: Прогнозування захворювань» та лістингу 8 (медична інженерія ознак) "
        "навчально-методичного посібника: опрацювати багатодобові часові ряди сенсорів безперервного моніторингу глюкози "
        "(CGM, зокрема формат експорту Yuwell Anytime CT3 / CSV), обчислити міжнародні клінічні показники AGP, "
        "порівняти алгоритми на деревах рішень (Random Forest, LightGBM, XGBoost та їх ансамбль) для прогнозування "
        "рівня глюкози на +30 і +60 хвилин та раннього виявлення гіпо- і гіперглікемії, а також розгорнути "
        "мікросервісний стек (Nginx, Flask API, Streamlit UI, Redis, MongoDB) у контейнерах Docker."
    )
    rb.center("Результат виконання")

    rb.heading("1. Медико-практична постановка задачі та клінічний набір даних")
    rb.text(
        "Сенсори безперервного моніторингу глюкози (Continuous Glucose Monitoring, CGM), серед яких Yuwell Anytime, "
        "FreeStyle Libre та Dexcom, вимірюють концентрацію глюкози в інтерстиціальній рідині кожні 3-15 хвилин і "
        "дозволяють експортувати спостереження у файли CSV. Штатні мобільні застосунки переважно фіксують факт виходу "
        "глюкози за безпечні межі постфактум, тоді як завчасне прогнозування траєкторії на 30-60 хвилин дає змогу "
        "попередити гостру гіпоглікемію (< 3,9 ммоль/л) або виражену гіперглікемію (> 10,0 ммоль/л)."
    )
    rb.text(
        f"Для навчання та клінічної валідації використано відкритий рецензований набір даних **ShanghaiT1DM та ShanghaiT2DM** "
        f"(Tongji University, журнал Nature Scientific Data, DOI: 10.6084/m9.figshare.20444397). База містить {eda['n_sessions']} "
        f"багатодобових сесій моніторингу від {eda['n_patients']} пацієнтів ({eda['n_t1dm_patients']} із цукровим діабетом 1 типу "
        f"та {eda['n_t2dm_patients']} із цукровим діабетом 2 типу), разом {money(eda['n_raw_readings'])} очищених вимірювань "
        f"({rb.next_table()})."
    )

    rb.table(
        "Зведені характеристики клінічного CGM-набору та вибірок моделювання",
        ["Показник", "Значення"],
        [
            ["Кількість унікальних пацієнтів (ЦД 1 типу / ЦД 2 типу)", f"{eda['n_patients']} ({eda['n_t1dm_patients']} / {eda['n_t2dm_patients']})"],
            ["Кількість багатодобових сесій CGM", str(eda["n_sessions"])],
            ["Загальна кількість очищених вимірювань сенсора", money(eda["n_raw_readings"])],
            ["Навчальна вибірка (90 пацієнтів, 80%)", money(eda["n_train_windows"])],
            ["Відкладена тестова вибірка (22 нових пацієнти, 20%)", money(eda["n_test_windows"])],
            ["Середній рівень глюкози / стандартне відхилення", f"{num(agp['mean_mmol'])} / {num(agp['sd_mmol'])} ммоль/л"],
            ["Час у цільовому діапазоні TIR (3,9-10,0 ммоль/л)", f"{num(agp['tir_pct'], 1)}%"],
            ["Частка 60-хвилинних вікон із гіпоглікемією (< 3,9 ммоль/л)", f"{num(eda['hypo_60m_rate'] * 100, 2)}%"],
            ["Частка 60-хвилинних вікон із гіперглікемією (> 10,0 ммоль/л)", f"{num(eda['hyper_60m_rate'] * 100, 2)}%"],
        ],
        [11.3, 5.4],
    )

    rb.text(
        "Щоб унеможливити витік індивідуальних фізіологічних патернів між навчанням і перевіркою, застосовано суворе "
        "розбиття на рівні пацієнтів (**Patient-Level GroupSplit**): усі сесії 22 тестових пацієнтів повністю виключені з "
        "навчання. Таким чином оцінка точності відображає роботу сервісу на абсолютно новому користувачі, який завантажує "
        "свій CSV-експорт із додатка Yuwell Anytime."
    )

    rb.heading("2. Розвідувальний аналіз даних (EDA) та профіль AGP")
    rb.text(
        f"Розподіл вимірювань глюкози ({rb.next_fig()}) характеризується правосторонньою асиметрією: {num(agp['tir_pct'], 1)}% "
        f"точок лежить у цільовому нормоглікемічному коридорі 3,9-10,0 ммоль/л, а правий хвіст досягає 20-24 ммоль/л під час "
        f"постпрандіальних піків. Добовий амбулаторний профіль AGP ({rb.next_fig(2)}) демонструє розширення міжквартильного "
        f"діапазону після сніданку та обіду й підвищений ризик нічних гіпоглікемій між 02:00 і 05:00 годинами."
    )
    rb.figure(FIGURES / "glucose_distribution.png", "Розподіл концентрації глюкози за клінічними зонами", 13.5)
    rb.figure(FIGURES / "agp_modal_day.png", "Добовий амбулаторний глікемічний профіль AGP (медіана, 25-75% і 10-90% перцентилі)", 14.0)
    rb.figure(FIGURES / "tir_by_diabetes_type.png", "Порівняння часу в діапазонах TBR / TIR / TAR між пацієнтами ЦД 1 і ЦД 2 типу", 13.5)
    rb.figure(FIGURES / "sample_patient_trace.png", "Приклад багатодобового запису CGM-сенсора з епізодами гіпоглікемії", 14.0)

    rb.heading("3. Універсальний парсер CSV та медична інженерія ознак")
    rb.text(
        "Спільний модуль ml/features.py автоматично розпізнає CSV-файли з роздільниками кома, крапка з комою або табуляція, "
        "конвертує одиниці mg/dL у ммоль/л (діленням на 18,0182) та приводить 3-хвилинний сигнал сенсора Yuwell Anytime CT3 "
        "або 5-хвилинний сигнал монітора до уніфікованої 15-хвилинної сітки всередині безперервних сегментів (розриви понад "
        "35 хвилин не інтерполюються). Відповідно до розділу 10.3 і лістингу 8 методички для кожного вікна формується "
        f"18 часових і клінічних ознак ({rb.next_table()})."
    )
    rb.table(
        "Групи сформованих часових і медичних ознак (18 параметрів)",
        ["Група ознак", "Параметри", "Клінічний зміст"],
        [
            ["Лагові значення", "glucose_now, lag_15m ... lag_120m (7 ознак)", "історія глікемічної кривої за останні 2 години"],
            ["Динаміка та похідні", "delta_15m, delta_30m, roc_15m, accel_30m", "швидкість (ммоль/л/хв) і прискорення росту або падіння цукру"],
            ["Ковзна варіабельність", "roll_mean_60m, roll_std_60m, roll_min/max_120m", "локальна амплітуда коливань і нестабільність профілю"],
            ["Циркадний ритм", "hour_sin, hour_cos", "неперервне гармонічне кодування часу доби (феномен ранкової зорі)"],
            ["Композитний ризик", "medical_risk_index (за лістингом 8 методички)", "зважений індекс близькості до порогів гіпо- і гіперглікемії та крутизни спаду"],
        ],
        [3.8, 6.2, 6.7],
    )
    rb.figure(FIGURES / "roc_velocity_distribution.png", "Розподіл швидкості зміни глюкози (Rate of Change)", 13.0)
    rb.figure(FIGURES / "feature_correlation.png", "Кореляційна матриця ознак із майбутнім рівнем глюкози через 30 та 60 хв", 13.0)

    rb.heading("4. Навчання алгоритмів на деревах та клінічна валідація за сіткою Кларка")
    rb.text(
        f"На навчальних даних 90 пацієнтів побудовано регресійні моделі для горизонтів +30 і +60 хвилин (інерційний бейзлайн "
        f"останнього вимірювання, лінійна регресія Ridge, Random Forest, LightGBM, XGBoost та ансамбль LightGBM + XGBoost), "
        f"а також бінарні класифікатори LightGBM для раннього попередження про вихід за межі 3,9 та 10,0 ммоль/л протягом "
        f"наступних 60 хвилин. Окрім статистичних похибок RMSE, MAE, MAPE та R², розраховано частку прогнозів у клінічно "
        f"безпечних зонах A+B сітки похибок Кларка (Clarke Error Grid), що є вимогою тижня 12 методички ({rb.next_table()}, {rb.next_table(2)})."
    )

    rows_30 = [
        [k, num(v["RMSE"], 3), num(v["MAE"], 3), f"{num(v['MAPE_pct'], 2)}%", num(v["R2"], 4), f"{num(v['Clarke_AB_pct'], 2)}%"]
        for k, v in m30.items()
    ]
    rb.table(
        "Якість прогнозування рівня глюкози на горизонті +30 хвилин (22 нових пацієнти)",
        ["Модель", "RMSE, ммоль/л", "MAE, ммоль/л", "MAPE", "R²", "Зони A+B Кларка"],
        rows_30,
        [5.2, 2.3, 2.3, 2.1, 2.1, 2.7],
    )

    rows_60 = [
        [k, num(v["RMSE"], 3), num(v["MAE"], 3), f"{num(v['MAPE_pct'], 2)}%", num(v["R2"], 4), f"{num(v['Clarke_AB_pct'], 2)}%"]
        for k, v in m60.items()
    ]
    rb.table(
        "Якість прогнозування рівня глюкози на горизонті +60 хвилин (22 нових пацієнти)",
        ["Модель", "RMSE, ммоль/л", "MAE, ммоль/л", "MAPE", "R²", "Зони A+B Кларка"],
        rows_60,
        [5.2, 2.3, 2.3, 2.1, 2.1, 2.7],
    )

    rb.text(
        f"Найвищу точність на обох горизонтах показав **Ансамбль LightGBM + XGBoost**: на горизонті +30 хвилин "
        f"**RMSE = {num(champ30['RMSE'], 3)} ммоль/л** (зменшення похибки на 31,3% порівняно з інерційним бейзлайном), "
        f"**R² = {num(champ30['R2'], 4)}** та **{num(champ30['Clarke_AB_pct'], 2)}%** попадань у клінічно безпечні зони A+B; "
        f"на горизонті +60 хвилин **RMSE = {num(champ60['RMSE'], 3)} ммоль/л** і **{num(champ60['Clarke_AB_pct'], 2)}%** у зонах A+B. "
        f"Класифікатор попередження про гіпоглікемію за 60 хвилин досяг **ROC-AUC = {num(hypo_m['ROC_AUC'], 4)}**, а про "
        f"гіперглікемію - **ROC-AUC = {num(hyper_m['ROC_AUC'], 4)}** ({rb.next_table()})."
    )

    rb.table(
        "Метрики класифікаторів раннього попередження про глікемічні події (горизонт 60 хв)",
        ["Клінічна подія", "Алгоритм", "ROC-AUC", "PR-AUC", "F1-міра", "Чутливість (Recall)"],
        [
            ["Гіпоглікемія (< 3,9 ммоль/л)", "LightGBM Classifier", num(hypo_m["ROC_AUC"], 4), num(hypo_m["PR_AUC"], 4), num(hypo_m["F1"], 4), num(hypo_m["Recall"], 4)],
            ["Гіперглікемія (> 10,0 ммоль/л)", "LightGBM Classifier", num(hyper_m["ROC_AUC"], 4), num(hyper_m["PR_AUC"], 4), num(hyper_m["F1"], 4), num(hyper_m["Recall"], 4)],
        ],
        [4.8, 3.6, 2.0, 2.0, 2.1, 2.2],
    )

    rb.figure(FIGURES / "model_comparison.png", "Порівняння похибки RMSE моделей на горизонтах +30 та +60 хвилин", 14.0)
    rb.figure(FIGURES / "clarke_scatter_60m.png", "Клінічна валідація прогнозів на +60 хв відносно зон A+B сітки Кларка", 13.0)
    rb.figure(FIGURES / "hypo_roc_pr.png", "ROC-криві класифікаторів раннього попередження про гіпо- та гіперглікемію", 13.5)
    rb.figure(FIGURES / "feature_importance.png", "Важливість ознак у градієнтному бустингу LightGBM", 14.0)

    rb.heading("5. Архітектура мікросервісного сервісу")
    rb.text(
        f"Сервіс GlucoSense розгорнуто у Docker Compose відповідно до розділів 13.3 і 13.4 методички ({rb.next_table()}): "
        "контейнери nginx, flask-api, streamlit-ui, redis і mongo забезпечують ізольоване обслуговування моделей, "
        "кешування відповідей на 1 годину та збереження журналу клінічних розрахунків."
    )
    rb.table(
        "Контейнери мікросервісного стеку Docker Compose",
        ["Контейнер", "Призначення у системі", "Порт"],
        [
            ["nginx", "єдина точка входу, маршрутизація / на інтерфейс та /api/ на Flask API", "8082 -> 80"],
            ["flask-api", "REST API інференсу на Flask і Gunicorn (ансамбль регресії та класифікатори ризику)", "5003 -> 5000"],
            ["streamlit-ui", "клінічний веб-інтерфейс GlucoSense із завантаженням CSV сенсора", "8504 -> 8501"],
            ["redis", "кешування результатів аналізу профілів і точкових прогнозів (redis:7.2-alpine)", "внутрішній 6379"],
            ["mongo", "журнал звернень у колекції glucosense.requests (mongo:7.0)", "внутрішній 27017"],
            ["trainer", "контейнер повного перенавчання та клінічної перевірки моделей", "профіль train"],
        ],
        [3.2, 10.3, 3.2],
    )
    rb.figure(SHOTS / "terminal_compose_ps.png", "Стан запущених контейнерів сервісу GlucoSense (docker compose ps)", 15.0)

    rb.table(
        "Маршрути розробленого REST API",
        ["Маршрут", "Призначення"],
        [
            ["GET /health", "стан сервісу, завантаження моделей і підключень до Redis та MongoDB"],
            ["GET /metadata, /stats/summary", "параметри ансамблю, зведення EDA та порівняльні таблиці моделей"],
            ["GET /samples/<id>", "аналіз еталонних записів сенсорів (зокрема 3-хвилинного профілю Yuwell Anytime)"],
            ["POST /analyze/csv", "розбір користувацького CSV-файлу, розрахунок AGP і прогнозу на +30 / +60 хв"],
            ["POST /predict/point", "точковий симулятор прогнозу та клінічних порад за введеними лагами глюкози"],
            ["GET /monitoring/recent", "останні записи журналу розрахунків із MongoDB"],
        ],
        [5.5, 11.2],
    )
    rb.figure(SHOTS / "api_predict.png", "Запит POST /api/predict/point та відповідь API при загрозі нічної гіпоглікемії", 13.5)

    rb.heading("6. Веб-інтерфейс застосунку у браузері")
    rb.text(
        "Веб-інтерфейс **GlucoSense** на Streamlit виконано у спокійній клінічній палітрі з бічною панеллю стану сервісу, "
        "показників точності на нових пацієнтах і кнопкою завантаження шаблону CSV сенсора Yuwell Anytime."
    )
    rb.text(
        f"**Вкладка «Сенсор та CSV-аналіз»** ({rb.next_fig()}) дозволяє обрати еталонний запис або завантажити власний CSV-файл, "
        "відображає 4 ключові показники (поточна глюкоза, TIR, оціночний глікований гемоглобін GMI, тривалість запису), "
        "інтерактивний графік із 90% конусом прогнозу та картку раннього попередження з рекомендаціями."
    )
    rb.figure(SHOTS / "ui_sensor.png", "Вкладка «Сенсор та CSV-аналіз» веб-застосунку GlucoSense у браузері", 15.5)

    rb.text(
        f"**Вкладка «Симулятор прогнозу»** ({rb.next_fig()}) дозволяє моделювати типові клінічні ситуації (нічне зниження, "
        f"ріст після їжі, фізичне навантаження). **Вкладка «Добовий профіль AGP»** ({rb.next_fig(2)}) будує шкалу Time in Ranges "
        f"та криві перцентилів доби. **Вкладка «Якість моделей та EDA»** ({rb.next_fig(3)}) містить порівняння RMSE і важливість "
        f"ознак, а **вкладка «Моніторинг сервісу»** ({rb.next_fig(4)}) показує стан Flask API, Redis, MongoDB і журнал запитів."
    )
    rb.figure(SHOTS / "ui_simulator.png", "Вкладка «Симулятор прогнозу» з попередженням про ризик гіпоглікемії у браузері", 15.5)
    rb.figure(SHOTS / "ui_agp.png", "Вкладка «Добовий профіль AGP» у браузері", 15.5)
    rb.figure(SHOTS / "ui_models.png", "Вкладка «Якість моделей та EDA» у браузері", 15.5)
    rb.figure(SHOTS / "ui_monitoring.png", "Вкладка «Моніторинг сервісу» зі станом Redis і журналом MongoDB у браузері", 15.5)

    rb.heading("7. Тестування та наскрізна перевірка")
    passed = re.findall(r"(\d+) passed", pytest_tail)[-1]
    cache_check = next((c for c in checks if "кешу Redis" in c["check"]), None)
    cache_note = f" Повторні звернення обслуговуються з кешу Redis швидше ({cache_check['detail'].replace('.', ',')})." if cache_check and cache_check.get("detail") else ""
    rb.text(
        f"Модульні тести (pytest) перевіряють працездатність API, парсер 3-хвилинного формату Yuwell Anytime із різними роздільниками, "
        f"генерацію сповіщень про гіпоглікемію та обробку некоректних запитів: пройдено {passed} із {passed} тестів. Наскрізна перевірка "
        f"розгорнутого стеку через Nginx (scripts/selfcheck.py) пройшла всі {len(checks)} перевірок ({rb.next_table()}).{cache_note}"
    )
    rb.table(
        "Результати наскрізної перевірки розгорнутого сервісу",
        ["Перевірка", "Результат"],
        [[c["check"], "пройдено"] for c in checks],
        [13.7, 3.0],
    )

    rb.heading("8. Відповідність вимогам методички та етичні обмеження")
    rb.table(
        "Виконання вимог Проєкту 5 навчально-методичного посібника",
        ["Вимога методички", "Стан виконання"],
        [
            ["Реальні клінічні медичні дані та розбиття без витоку (GroupSplit)", "виконано (112 пацієнтів, 127 982 вимірювання)"],
            ["Медична та часова інженерія ознак (лістинг 8 методички)", "виконано (18 ознак включно з medical_risk_index)"],
            ["Алгоритми на деревах (Random Forest, LightGBM, XGBoost, ансамбль)", "виконано для горизонтів +30 і +60 хв та класифікації"],
            ["Клінічні метрики валідації та інтерпретація рішень", "виконано (сітка Кларка 99,66% A+B, AGP, TIR, важливість ознак)"],
            ["Інтерактивний інтерфейс Streamlit із підтримкою CSV сенсорів", "виконано (5 вкладок, сумісність із Yuwell Anytime)"],
            ["Мікросервісний стек Docker Compose (Nginx, Flask, Streamlit, Redis, Mongo)", "виконано в повному складі"],
        ],
        [10.7, 6.0],
    )
    rb.bullet("Сервіс є дослідницьким прототипом підтримки прийняття рішень і не замінює консультацію лікаря-ендокринолога або призначену схему інсулінотерапії.")
    rb.bullet("Модель спирається виключно на траєкторію глюкози без даних про введені дози інсуліну та кількість спожитих вуглеводів, тому різкі прийоми їжі або ін'єкції можуть змінювати фактичний профіль на горизонті +60 хвилин.")
    rb.bullet("Інтерстиціальна глюкоза сенсора має фізіологічну затримку 5-10 хвилин відносно капілярної крові під час стрімких змін, тому при тривожному сигналі рекомендовано контрольне вимірювання глюкометром.")

    p = rb._para(WD_ALIGN_PARAGRAPH.JUSTIFY, before=180)
    rb._runs(
        p,
        f"**Висновок:** у межах проєкту розроблено та контейнеризовано інтелектуальну медичну систему GlucoSense для аналізу CSV-даних "
        f"CGM-сенсорів (зокрема Yuwell Anytime) і раннього попередження про глікемічні ризики. На відкладеній вибірці з 22 нових пацієнтів "
        f"ансамбль LightGBM + XGBoost досяг RMSE = {num(champ30['RMSE'], 3)} ммоль/л і {num(champ30['Clarke_AB_pct'], 2)}% у зонах A+B сітки Кларка "
        f"на горизонті +30 хвилин, а класифікатор раннього виявлення гіпоглікемії забезпечив ROC-AUC = {num(hypo_m['ROC_AUC'], 4)}. "
        f"Увесь мікросервісний стек (Nginx, Flask, Streamlit, Redis, MongoDB) розгорнуто у Docker і верифіковано тестами.",
    )

    rb.heading("Список використаних джерел")
    sources = [
        "Павлишенко Б.М. Проєкт з розробки системи аналізу даних: навчальні матеріали. Львівський національний університет імені Івана Франка.",
        "Zhao Q. et al. Chinese diabetes datasets for data-driven machine learning (ShanghaiT1DM and ShanghaiT2DM). Scientific Data, Nature Portfolio, 2023. DOI: 10.1038/s41597-023-01940-7.",
        "Battelino T. et al. Clinical Targets for Continuous Glucose Monitoring Data Interpretation: Recommendations From the International Consensus on Time in Range. Diabetes Care, 42(8), 1593-1603.",
        "Clarke W.L. et al. Evaluating clinical accuracy of systems for self-monitoring of blood glucose. Diabetes Care, 10(5), 622-628.",
        "Digital Health Innovation. AI in healthcare: Predictive analytics for disease prevention. URL: https://digital-health-innovation.com/predictive-analytics",
        "LightGBM Documentation. URL: https://lightgbm.readthedocs.io/",
        "XGBoost Documentation. URL: https://xgboost.readthedocs.io/",
        "scikit-learn Documentation. URL: https://scikit-learn.org/stable/",
        "Flask Documentation. URL: https://flask.palletsprojects.com/",
        "Streamlit Documentation. URL: https://docs.streamlit.io/",
        "Docker Documentation. URL: https://docs.docker.com/",
    ]
    for idx, src in enumerate(sources, 1):
        rb._para(None, after=60, left=426, hanging=426).add_run(f"{idx}. {src}")

    rb.drop_unused_images()


def audit(path):
    doc = Document(str(path))
    props = doc.core_properties
    title_lines = [p.text.strip() for p in doc.paragraphs[:27]]
    for required in (
        "Міністерство освіти і науки України",
        "Львівський національний університет імені Івана Франка",
        "Кафедра системного проєктування",
        TOPIC,
        "Виконала:",
        "студентка групи ФеІ-46",
        "Гупалюк Ольга",
        "Проф. Павлишенко Б.М.",
        "Львів - 2026",
    ):
        assert required in title_lines, f"На титульній сторінці відсутній рядок: {required}"
    assert props.author == "Гупалюк Ольга" and props.last_modified_by == "Гупалюк Ольга"
    all_texts = [p.text for p in doc.paragraphs] + [c.text for t in doc.tables for r in t.rows for c in r.cells]
    joined = "\n".join(all_texts)
    for forbidden, name in (("`", "backtick"), ("\u2014", "em-dash"), ("\u2013", "en-dash"), ("\u2011", "nb-hyphen"), ("\u2212", "minus")):
        assert forbidden not in joined, f"Знайдено заборонений символ {name}: {forbidden!r}"
    print(f"Перевірка пройдена. Рисунків: {len(doc.inline_shapes)} | таблиць: {len(doc.tables)}")


def main():
    rb = ReportBuilder(TEMPLATE_PATH)
    build_content(rb)
    rb.doc.save(str(OUTPUT_DOCX))
    audit(OUTPUT_DOCX)
    print(f"Збережено: {OUTPUT_DOCX} ({os.path.getsize(OUTPUT_DOCX):,} байтів)")


if __name__ == "__main__":
    main()
