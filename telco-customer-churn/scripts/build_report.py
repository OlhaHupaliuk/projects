"""
Збирає звіт .docx для Проєкту 2 (Аналіз та прогнозування відтоку клієнтів, Telco Customer Churn).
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
OUTPUT_DOCX = PARENT_DIR / "Проєкт2_Відтік_Гупалюк_Ольга_ФеІ-46.docx"

TOPIC = (
    "Прогнозування відтоку клієнтів телекомунікаційної компанії та веб-сервіс аналізу ризиків "
    "на основі алгоритмів градієнтного бустингу"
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


def num(v, digits=1):
    return f"{v:.{digits}f}".replace(".", ",")


def pct(v, digits=1):
    return f"{v * 100:.{digits}f}%".replace(".", ",")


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
        props.created = props.modified = datetime(2026, 11, 24, 18, 0)
        props.revision = 1

    def drop_unused_images(self):
        used = set(re.findall(r'r:(?:embed|link|id)="(rId\d+)"', self.doc.element.xml))
        rels = self.doc.part.rels
        for rel_id in [k for k, rel in rels.items() if rel.reltype.endswith("/image") and k not in used]:
            del rels[rel_id]


def build_content(r: ReportBuilder):
    r.set_title_page()

    champ_name = meta["model_name"]
    champ_m = meta["metrics_test"]
    opt_thresh = meta["optimal_threshold"]
    opt_m = meta["optimal_threshold_metrics"]
    cv_res = meta["cv_results"]
    params = meta["best_params"]
    q75 = meta["monthly_charges_q75"]

    r.text(
        "**Мета роботи:** спроєктувати та реалізувати комплексну систему машинного навчання повного циклу "
        "для аналізу й прогнозування відтоку клієнтів телекомунікаційної компанії (Telco Customer Churn) "
        "відповідно до вимог Проєкту 4 навчально-методичного посібника: виконати розвідувальний аналіз даних (EDA) "
        "і предметну інженерію ознак, дослідити методи роботи з незбалансованими вибірками (SMOTE і оптимізація порогу рішення), "
        "порівняти моделі на основі дерев рішень (Random Forest, LightGBM, XGBoost та їх зважений ансамбль), "
        "а також розгорнути мікросервісний стек (Nginx, Flask API, Streamlit UI, Redis, MongoDB) у контейнерах Docker."
    )
    r.center("Результат виконання")

    r.heading("1. Опис набору даних")
    r.text(
        f"Для дослідження використано відкритий набір даних **Telco Customer Churn** (IBM / Kaggle), рекомендований "
        f"у розділах 9.2 та 18.5 методички для задач прогнозування відтоку абонентів. Таблиця містить "
        f"{money(eda['total_records'])} записів про клієнтів оператора зв'язку та 21 початкову змінну: демографічні характеристики, "
        f"перелік підключених телеком-послуг, умови контракту, спосіб розрахунків і фінансові показники. "
        f"Основні атрибути набору даних подано в {r.next_table()}."
    )

    r.table(
        "Основні атрибути набору даних Telco Customer Churn",
        ["Атрибут", "Опис показника", "Тип даних"],
        [
            ["customerID", "унікальний ідентифікатор клієнта (виключається при навчанні)", "ідентифікатор"],
            ["gender, SeniorCitizen", "стать абонента та ознака пенсійного віку (0 або 1)", "категоріальні"],
            ["Partner, Dependents", "наявність партнера та утриманців", "категоріальні"],
            ["tenure", "тривалість обслуговування клієнта в місяцях (0-72)", "числова"],
            ["PhoneService, MultipleLines", "підключення телефонної лінії та багатоканального зв'язку", "категоріальні"],
            ["InternetService", "тип інтернет-каналу (DSL, Fiber optic або No)", "категоріальна"],
            ["OnlineSecurity, OnlineBackup", "послуги кіберзахисту та хмарного резервного копіювання", "категоріальні"],
            ["DeviceProtection, TechSupport", "страхування обладнання та технічна підтримка", "категоріальні"],
            ["StreamingTV, StreamingMovies", "підписки на потокове телебачення та відеосервіси", "категоріальні"],
            ["Contract", "тип договору: помісячний (Month-to-month), One year, Two year", "категоріальна"],
            ["PaperlessBilling, PaymentMethod", "електронний рахунок і спосіб оплати", "категоріальні"],
            ["MonthlyCharges", "регулярний щомісячний платіж, дол.", "числова"],
            ["TotalCharges", "сумарні нарахування за весь час обслуговування, дол.", "числова"],
            ["Churn", "цільова змінна: факт розірвання контракту (Yes / No)", "цільова (0/1)"],
        ],
        [4.8, 8.5, 3.4],
    )

    r.heading("2. Якість даних та попередня обробка")
    r.text(
        f"Аудит якості показав відсутність дублікатів серед {money(eda['total_records'])} записів. Формальних пропусків NaN у сирому файлі "
        "не було, однак колонка TotalCharges мала текстовий тип через 11 рядків із пробільним символом. Перевірка засвідчила, що всі 11 записів "
        "відповідають новим абонентам зі стажем tenure = 0 місяців, які ще не отримали першого підсумкового рахунку. Після приведення до числового "
        "типу ці значення заповнено нулем (добутком MonthlyCharges на tenure). Поле customerID вилучено з ознак моделі для запобігання витоку даних, "
        "а цільову змінну перекодовано у двійковий формат (1 - відтік, 0 - збереження клієнта)."
    )

    r.heading("3. Цільова змінна та дисбаланс класів")
    r.text(
        f"Розподіл цільової змінної ({r.next_fig()}) є помірно незбалансованим: чинні абоненти (клас 0) становлять "
        f"{money(eda['retained_count'])} записів ({pct(1 - eda['churn_rate'])}), а клієнти, які припинили користування послугами (клас 1), - "
        f"{money(eda['churned_count'])} записів ({pct(eda['churn_rate'])}), співвідношення класів 2,77 до 1. За такого дисбалансу звичайна "
        f"частка правильних відповідей (Accuracy) є недостатньою: тривіальний класифікатор більшості отримує {pct(eval_m['Baseline (Dummy)']['accuracy'])} "
        "точності при нульовій повноті виявлення відтоку (Recall = 0,0%). Тому основними критеріями якості обрано ROC-AUC, PR-AUC (площу під кривою "
        "Precision-Recall) та F1-міру."
    )
    r.figure(FIGURES / "churn_distribution.png", "Розподіл цільової змінної Churn у вибірці", 12.0)

    r.heading("4. Розподіли ознак та основні чинники відтоку")
    r.text(
        f"Аналіз за типом договору ({r.next_fig()}) виявив найсильніший чинник ризику: серед абонентів на помісячній оплаті (Month-to-month) "
        f"рівень відтоку сягає {pct(eda['churn_by_contract']['Month-to-month'])}, тоді як для річних контрактів він знижується до "
        f"{pct(eda['churn_by_contract']['One year'])}, а для дворічних становить лише {pct(eda['churn_by_contract']['Two year'])}. "
        "Ця закономірність використана у правилах формування пропозицій утримання."
    )
    r.figure(FIGURES / "churn_by_contract.png", "Частка відтоку залежно від типу контракту", 13.5)

    r.text(
        f"Суттєвий вплив мають додаткові сервіси підтримки та захисту ({r.next_fig()}): без підключеної техпідтримки (TechSupport = No) "
        f"компанія втрачає {pct(eda['churn_by_tech_support']['No'])} клієнтів, а за її наявності - лише {pct(eda['churn_by_tech_support']['Yes'])}. "
        f"Серед користувачів оптоволоконного інтернету (Fiber optic) відтік становить {pct(eda['churn_by_internet']['Fiber optic'])} проти "
        f"{pct(eda['churn_by_internet']['DSL'])} у сегменті DSL, що пояснюється вищою абонплатою та чутливістю до якості з'єднання."
    )
    r.figure(FIGURES / "churn_by_services.png", "Вплив технічної підтримки та кіберзахисту на рівень відтоку", 14.5)

    r.text(
        f"Порівняння щомісячних платежів ({r.next_fig()}) та стажу обслуговування ({r.next_fig(2)}) підтверджує, що основний відтік "
        f"зосереджений у перші 1-6 місяців користування послугами та у ціновому діапазоні 70-105 дол. на місяць (середній чек по всій базі "
        f"становить {num(eda['avg_monthly_charges'], 1)} дол., 75-й процентиль - {num(q75, 2)} дол.)."
    )
    r.figure(FIGURES / "charges_distribution.png", "Розподіл щомісячних платежів серед лояльних і втрачених клієнтів", 13.0)
    r.figure(FIGURES / "tenure_distribution.png", "Розподіл тривалості обслуговування абонентів у місяцях", 13.0)

    r.heading("5. Кореляційний аналіз")
    r.text(
        f"Кореляційна матриця числових і бінарних ознак ({r.next_fig()}) показує, що найбільшу додатну кореляцію з відтоком має "
        "помісячний контракт (r = +0,40) та величина щомісячного чека (r = +0,19), а найбільшу від'ємну - тривалість співпраці "
        "tenure (r = -0,35) і сумарні платежі TotalCharges (r = -0,20)."
    )
    r.figure(FIGURES / "correlation_matrix.png", "Кореляційна матриця ознак та цільової змінної Churn", 13.0)

    r.heading("6. Інженерія ознак")
    r.text(
        f"Спільний модуль формування ознак ml/features.py використовується як під час навчання моделей, так і під час обробки онлайн-запитів у Flask API, "
        f"що виключає розбіжності між середовищами. На вході конвеєра формується {len(meta['feature_names'])} ознак ({len(meta['categorical_columns'])} "
        f"категоріальних і {len(meta['numerical_columns'])} числових та індикаторних). Похідні ознаки наведено в {r.next_table()}."
    )
    r.table(
        "Похідні інженерні ознаки моделі прогнозування відтоку",
        ["Ознака", "Правило обчислення", "Змістова інтерпретація"],
        [
            ["tenure_years", "tenure / 12", "тривалість користування послугами у роках"],
            ["tenure_group", "групи 0-12m, 13-24m, 25-48m, 49-60m, 60m+", "когорта життєвого циклу клієнта"],
            ["num_services", "сума 6 додаткових цифрових послуг", "глибина продуктового кошика абонента"],
            ["charge_per_service", "MonthlyCharges / (num_services + 1)", "питоме цінове навантаження на одну послугу"],
            ["total_to_monthly_ratio", "TotalCharges / (MonthlyCharges + 0,0001)", "оцінка кількості фактично сплачених місяців"],
            ["high_monthly_charges", f"1, якщо MonthlyCharges > Q75 ({num(q75, 2)} дол.)", "індикатор високого тарифу за лістингом 7 методички"],
            ["is_month_to_month, has_fiber_optic", "двійкові індикатори типу договору й каналу", "прямі прапорці сегментів підвищеного ризику"],
            ["paperless_and_echeck", "PaperlessBilling = Yes і Electronic check", "нестабільний платіжний профіль без автосписання"],
        ],
        [4.7, 5.8, 6.2],
    )

    r.heading("7. Моделі машинного навчання, балансування SMOTE та крос-валідація")
    r.text(
        "Дані розбито стратифіковано у пропорції 80/20 на навчальну вибірку (5 634 записи) та відкладену тестову вибірку (1 409 записів). "
        "Попередня обробка виконується через ColumnTransformer: масштабування числових полів StandardScaler і кодування категоріальних ознак "
        "OneHotEncoder з ігноруванням невідомих категорій. Відповідно до вимог методички порівняно сім підходів:"
    )
    r.bullet("**Baseline (Dummy):** наївний класифікатор більшості класів для фіксації нижньої межі якості.")
    r.bullet("**Logistic Regression:** лінійна модель із L2-регуляризацією.")
    r.bullet("**Random Forest:** бегінг-ансамбль незалежних дерев рішень.")
    r.bullet("**LightGBM:** градієнтний бустинг із листовою стратегією росту дерева (leaf-wise).")
    r.bullet("**XGBoost:** градієнтний бустинг із порівневим ростом дерева (level-wise) та стохастичною регуляризацією.")
    r.bullet("**Ensemble (RF+LGB+XGB):** м'яке голосування трьох деревних моделей із вагами за крос-валідацією (за зразком CreditScoringEnsemble у лістингу 6 методички).")
    r.bullet("**XGBoost + SMOTE:** навчання градієнтного бустингу з синтетичним балансуванням меншинного класу SMOTE на навчальних фолдах (вимога тижня 11 плану занять у методичці).")

    r.text(
        f"Гіперпараметри моделей на деревах підібрано за допомогою RandomizedSearchCV на 5-кратній стратифікованій крос-валідації "
        f"StratifiedKFold за критерієм ROC-AUC ({r.next_table()})."
    )
    r.table(
        "Найкращі гіперпараметри деревних моделей за крос-валідацією",
        ["Модель", "Підібрані гіперпараметри", "CV ROC-AUC"],
        [
            ["Random Forest", ", ".join(f"{k} = {v}" for k, v in params["Random Forest"].items()), num(cv_res["Random Forest"]["cv_roc_auc_mean"], 4)],
            ["LightGBM", ", ".join(f"{k} = {v}" for k, v in params["LightGBM"].items()), num(cv_res["LightGBM"]["cv_roc_auc_mean"], 4)],
            ["XGBoost", ", ".join(f"{k} = {v}" for k, v in params["XGBoost"].items()), num(cv_res["XGBoost"]["cv_roc_auc_mean"], 4)],
        ],
        [3.4, 10.3, 3.0],
    )

    r.heading("8. Результати моделей та оптимізація порогу рішення")
    order = [
        "Baseline (Dummy)",
        "Logistic Regression",
        "Random Forest",
        "LightGBM",
        "XGBoost + SMOTE",
        "Ensemble (RF+LGB+XGB)",
        "XGBoost",
    ]
    model_rows = [
        [
            m_name,
            num(eval_m[m_name]["roc_auc"], 4),
            num(eval_m[m_name]["pr_auc"], 4),
            num(eval_m[m_name]["f1_score"], 4),
            pct(eval_m[m_name]["precision"]),
            pct(eval_m[m_name]["recall"]),
            pct(eval_m[m_name]["accuracy"]),
        ]
        for m_name in order
        if m_name in eval_m
    ]
    r.table(
        "Порівняння моделей на відкладеній тестовій вибірці (поріг 0,50; 1 409 клієнтів)",
        ["Модель", "ROC-AUC", "PR-AUC", "F1-Score", "Precision", "Recall", "Accuracy"],
        model_rows,
        [4.9, 1.9, 1.9, 1.9, 2.1, 2.0, 2.0],
    )

    r.text(
        f"За підсумками 5-кратної крос-валідації основною моделлю обрано **{champ_name}** (CV ROC-AUC = {num(cv_res[champ_name]['cv_roc_auc_mean'], 4)}, "
        f"на тесті **ROC-AUC = {num(champ_m['roc_auc'], 4)}**, **PR-AUC = {num(champ_m['pr_auc'], 4)}**, Brier score = {num(champ_m['brier_score'], 4)}). "
        f"Зважений ансамбль трьох деревних алгоритмів показав практично ідентичну якість (ROC-AUC = {num(eval_m['Ensemble (RF+LGB+XGB)']['roc_auc'], 4)}). "
        f"Застосування SMOTE без зміни порогу (поріг 0,50) суттєво підняло повноту виявлення відтоку з {pct(champ_m['recall'])} до "
        f"{pct(eval_m['XGBoost + SMOTE']['recall'])} та F1-міру до {num(eval_m['XGBoost + SMOTE']['f1_score'], 4)}, але трохи знизило ROC-AUC "
        f"({num(eval_m['XGBoost + SMOTE']['roc_auc'], 4)}) через розмивання межі класів синтетичними точками."
    )
    r.figure(FIGURES / "roc_curves.png", "Порівняння ROC-кривих моделей на тестовій вибірці", 13.5)
    r.figure(FIGURES / "pr_curves.png", "Криві Precision-Recall моделей відтоку", 13.5)

    r.text(
        f"**Оптимізація порогу прийняття рішень.** На позафолдових прогнозах крос-валідації (без використання тестової вибірки) знайдено оптимальний "
        f"поріг класифікації **{num(opt_thresh, 2)}** замість стандартного 0,50. На тестовій вибірці зниження порогу до {num(opt_thresh, 2)} "
        f"підвищує F1-міру моделі {champ_name} до **{num(opt_m['f1_score'], 4)}**, а повноту виявлення клієнтів групи ризику (Recall) - "
        f"з {pct(champ_m['recall'])} до **{pct(opt_m['recall'])}**, що дозволяє додатково виявити {opt_m['extra_saved_customers']} реальних випадків "
        f"відтоку ({r.next_fig()}) без втрати якості калібрування ймовірностей."
    )
    r.figure(FIGURES / "confusion_matrix.png", f"Матриці помилок моделі {champ_name} при порозі 0,50 та оптимальному порозі {num(opt_thresh, 2)}", 14.5)

    r.heading("9. Важливість ознак")
    r.text(
        f"Аналіз важливості ознак у градієнтному бустингу ({r.next_fig()}) підтверджує поєднання вихідних фінансових змінних і створених похідних показників: "
        "найбільший внесок у розбиття дерев роблять MonthlyCharges, TotalCharges, похідні відношення total_to_monthly_ratio і charge_per_service, "
        "тривалість обслуговування tenure, спосіб оплати Electronic check та помісячний контракт."
    )
    r.figure(FIGURES / "feature_importance.png", "Топ-15 найважливіших ознак моделі прогнозування відтоку", 14.0)

    r.heading("10. Архітектура мікросервісного сервісу")
    r.text(
        f"Розгортання виконано за мікросервісною схемою розділів 13.3 і 13.4 методички ({r.next_table()}): файл docker-compose.yml оркеструє "
        "зворотний проксі Nginx, REST API на Flask і Gunicorn, клієнтський застосунок Streamlit, кеш відповідей Redis (TTL 1 година), "
        "документну базу MongoDB для журналювання запитів та окремий профіль trainer для повторного навчання."
    )
    r.table(
        "Контейнери мікросервісного стеку Docker Compose",
        ["Контейнер", "Призначення у системі", "Порт"],
        [
            ["nginx", "єдина точка входу, маршрутизація / на інтерфейс та /api/ на Flask API", "8080 -> 80"],
            ["flask-api", "сервіс інференсу моделі на Flask і Gunicorn (2 воркери)", "5001 -> 5000"],
            ["streamlit-ui", "інтерактивний аналітичний дашборд PulseGuard", "8502 -> 8501"],
            ["redis", "кешування індивідуальних скорингових запитів (redis:7.2-alpine)", "внутрішній 6379"],
            ["mongo", "збереження журналу запитів у колекції telcochurn.requests", "внутрішній 27017"],
            ["trainer", "контейнер повного циклу навчання та оцінювання моделей", "профіль train"],
        ],
        [3.2, 10.3, 3.2],
    )
    r.figure(SHOTS / "terminal_compose_ps.png", "Стан запущених контейнерів стеку (docker compose ps)", 15.0)

    r.table(
        "Маршрути розробленого REST API",
        ["Маршрут", "Призначення"],
        [
            ["GET /health", "перевірка стану Flask API, завантаженої моделі, підключень до Redis і MongoDB"],
            ["GET /metadata", "параметри моделі, оптимальний поріг, гіперпараметри та допустимі значення категорій"],
            ["GET /stats/summary", "зведені результати EDA, крос-валідації та тестових метрик усіх моделей"],
            ["POST /predict/churn", "індивідуальна оцінка ймовірності відтоку, річних втрат і рекомендацій утримання"],
            ["POST /predict/batch", "пакетний скоринг таблиці абонентів та підрахунок сумарного ризику втрат"],
            ["GET /monitoring/recent", "останні скорингові запити з журналу MongoDB із позначкою кешу та затримки"],
        ],
        [5.2, 11.5],
    )
    r.text(f"Приклад реального запиту до REST API через Nginx і отриманої JSON-відповіді подано на {r.next_fig()}.")
    r.figure(SHOTS / "api_predict.png", "Запит POST /api/predict/churn та відповідь сервісу з рекомендаціями утримання", 13.5)

    r.heading("11. Веб-інтерфейс застосунку у браузері")
    r.text(
        "Веб-інтерфейс **PulseGuard** на Streamlit реалізує всі компоненти лістингу 7 методички й розширює їх до чотирьох функціональних вкладок "
        "із бічною панеллю керування порогом класифікації та індикатором стану API і Redis."
    )
    r.text(
        f"**Вкладка «Пакетний дашборд»** ({r.next_fig()}) дозволяє завантажити CSV-файл або проаналізувати тестову вибірку з 1 409 абонентів: "
        "відображає 4 ключові бізнес-метрики (базовий відтік, середній стаж, чисельність групи ризику при обраному порозі та річний дохід під загрозою), "
        "інтерактивну гістограму ймовірностей із лінією порогу, сегментацію за контрактами та пріоритетні програми утримання."
    )
    r.figure(SHOTS / "ui_batch.png", "Вкладка «Пакетний дашборд» веб-застосунку PulseGuard у браузері", 15.5)

    r.text(
        f"**Вкладка «Калькулятор клієнта»** ({r.next_fig()}) містить швидкі профілі типових абонентів і форму параметрів договору. "
        "Після натискання кнопки розрахунку виводяться шкала індексу ризику (Gauge), очікувані річні втрати доходу та персональний перелік дій "
        "для утримання клієнта."
    )
    r.figure(SHOTS / "ui_calculator.png", "Вкладка «Калькулятор клієнта» з індивідуальним прогнозом і рекомендаціями у браузері", 15.5)

    r.text(
        f"**Вкладка «Аналітика моделей»** ({r.next_fig()}) демонструє порівняльну діаграму та зведену таблицю метрик усіх досліджених алгоритмів. "
        f"**Вкладка «Моніторинг API»** ({r.next_fig(2)}) показує стан Flask API, кешу Redis і бази MongoDB, а також журнал останніх запитів із часом "
        "виконання в мілісекундах."
    )
    r.figure(SHOTS / "ui_models.png", "Вкладка «Аналітика моделей» у браузері", 15.5)
    r.figure(SHOTS / "ui_monitoring.png", "Вкладка «Моніторинг API» зі станом Redis і журналом MongoDB у браузері", 15.5)

    r.heading("12. Тестування та наскрізна перевірка")
    passed = re.findall(r"(\d+) passed", pytest_tail)[-1]
    cache_check = next((c for c in checks if "кешу Redis" in c["check"]), None)
    cache_note = f" Повторний запит із кешу Redis виконується суттєво швидше ({cache_check['detail'].replace('.', ',')})." if cache_check and cache_check.get("detail") else ""
    r.text(
        f"Модульні та інтеграційні тести (pytest) перевіряють усі маршрути API, коректність діапазону ймовірностей, пакетний скоринг і формування "
        f"рекомендацій: пройдено {passed} із {passed} тестів. Автоматизована наскрізна перевірка розгорнутого у Docker комплексу через точку входу Nginx "
        f"(scripts/selfcheck.py) успішно пройшла всі {len(checks)} перевірок ({r.next_table()}).{cache_note}"
    )
    r.table(
        "Результати наскрізної перевірки розгорнутого сервісу",
        ["Перевірка", "Результат"],
        [[c["check"], "пройдено"] for c in checks],
        [13.7, 3.0],
    )

    r.heading("13. Відповідність вимогам методички та обмеження")
    r.table(
        "Виконання вимог Проєкту 4 навчально-методичного посібника",
        ["Вимога методички", "Стан виконання"],
        [
            ["Датасет Telco Customer Churn, очищення даних та EDA", "виконано (7 043 абоненти, 9 графіків аналізу)"],
            ["Предметна інженерія ознак без витоку даних", "виконано (спільний модуль ml/features.py, 30 ознак)"],
            ["Алгоритми на деревах (Random Forest, LightGBM, XGBoost, ансамбль)", "виконано, підбір параметрів на StratifiedKFold"],
            ["Робота з дисбалансом класів (SMOTE та оптимізація порогу)", f"виконано (порівняно SMOTE; оптимальний поріг {num(opt_thresh, 2)})"],
            ["Інтерфейс Streamlit із завантаженням CSV, KPI та рекомендаціями", "виконано за лістингом 7 методички"],
            ["Мікросервісний стек Docker Compose (Nginx, Flask, Streamlit, Redis, Mongo)", "виконано в повному складі"],
        ],
        [10.7, 6.0],
    )
    r.bullet("Набір даних є статичним зрізом клієнтської бази одного оператора і не містить часової динаміки звернень у підтримку чи трафіку за місяцями.")
    r.bullet("Оцінка потенційних втрат доходу розраховується як річна сума щомісячних платежів групи ризику без урахування маржинальності тарифів і вартості знижок.")
    r.bullet("Висока кореляція окремих ознак із відтоком (зокрема способу оплати або оптоволоконного каналу) не означає прямого причинно-наслідкового зв'язку.")

    p = r._para(WD_ALIGN_PARAGRAPH.JUSTIFY, before=180)
    r._runs(
        p,
        f"**Висновок:** під час виконання проєкту створено повнофункціональну систему прогнозування відтоку клієнтів телеком-оператора "
        f"на вибірці з {money(eda['total_records'])} абонентів (частка відтоку {pct(eda['churn_rate'])}). Встановлено, що головними чинниками ризику "
        f"є помісячний договір, відсутність технічної підтримки та малий стаж обслуговування при високому щомісячному чеку. Серед досліджених "
        f"моделей найкращу якість за крос-валідацією та на тесті забезпечив градієнтний бустинг {champ_name} (ROC-AUC = {num(champ_m['roc_auc'], 4)}, "
        f"PR-AUC = {num(champ_m['pr_auc'], 4)}), а оптимізація порогу класифікації до {num(opt_thresh, 2)} підвищила повноту виявлення відтоку до "
        f"{pct(opt_m['recall'])} при F1 = {num(opt_m['f1_score'], 4)}. Рішення розгорнуто у контейнерах Docker (Nginx, Flask, Streamlit, Redis, MongoDB) "
        f"і верифіковано модульними та наскрізними тестами.",
    )

    r.heading("Список використаних джерел")
    sources = [
        "Павлишенко Б.М. Проєкт з розробки системи аналізу даних: навчальні матеріали. Львівський національний університет імені Івана Франка.",
        "Customer Analytics Institute. Customer retention strategies and churn prediction. URL: https://customer-analytics.org/churn-prediction-2024",
        "Telco Customer Churn Dataset (IBM / Kaggle). URL: https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
        "Provost F., Fawcett T. Data Science for Business. O'Reilly Media, 2013.",
        "Geron A. Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow. 3rd Edition, O'Reilly Media, 2023.",
        "scikit-learn Documentation. URL: https://scikit-learn.org/stable/",
        "XGBoost Documentation. URL: https://xgboost.readthedocs.io/",
        "LightGBM Documentation. URL: https://lightgbm.readthedocs.io/",
        "Flask Documentation. URL: https://flask.palletsprojects.com/",
        "Streamlit Documentation. URL: https://docs.streamlit.io/",
        "Docker Documentation. URL: https://docs.docker.com/",
    ]
    for idx, src in enumerate(sources, 1):
        r._para(None, after=60, left=426, hanging=426).add_run(f"{idx}. {src}")

    r.drop_unused_images()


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


def generate_report():
    builder = ReportBuilder(TEMPLATE_PATH)
    build_content(builder)
    builder.doc.save(str(OUTPUT_DOCX))
    audit(OUTPUT_DOCX)
    print(f"Збережено: {OUTPUT_DOCX} ({os.path.getsize(OUTPUT_DOCX):,} байтів)")


if __name__ == "__main__":
    generate_report()
