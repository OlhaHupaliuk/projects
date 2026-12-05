"""Збирає звіт .docx на основі оформлення зразка. Усі числа беруться з файлів результатів.

Запуск: python scripts/build_report.py <зразок.docx> <результат.docx>
"""
import copy
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
SHOTS = ROOT / "reports" / "screenshots"
TOPIC = "Прогнозування ціни короткострокової оренди житла в Лісабоні та веб-сервіс оцінки на основі ансамблю моделей"

eda = json.loads((METRICS / "eda_summary.json").read_text(encoding="utf-8"))
model = json.loads((METRICS / "model_metrics.json").read_text(encoding="utf-8"))
cleaning = json.loads((ROOT / "data/processed/cleaning_report.json").read_text(encoding="utf-8"))
checks = json.loads((METRICS / "selfcheck.json").read_text(encoding="utf-8"))
importance = pd.read_csv(METRICS / "permutation_importance.csv")
pytest_tail = (METRICS / "pytest_output.txt").read_text(encoding="utf-8-sig")

sys.path.insert(0, str(Path(__file__).parent))
FEATURE_LABELS = {
    "accommodates": "кількість гостей", "bedrooms": "спальні", "beds": "ліжка", "bathrooms": "ванні кімнати",
    "latitude": "широта", "longitude": "довгота", "distance_center_km": "відстань до центру",
    "number_of_reviews": "кількість відгуків", "review_scores_location": "оцінка розташування",
    "amenities_count": "кількість зручностей", "quote_nights": "ночей у котируванні", "shared_bath": "спільна ванна",
    "has_ac": "кондиціонер", "has_pool": "басейн", "room_type": "тип житла", "neighbourhood": "район",
    "property_type": "вид об'єкта", "review_scores_rating": "рейтинг", "checkin_month": "місяць заїзду",
    "host_listings": "оголошень у хоста", "minimum_nights": "мінімум ночей", "bedrooms_per_guest": "спалень на гостя",
    "baths_per_guest": "ванних на гостя", "beds_per_guest": "ліжок на гостя", "review_scores_cleanliness": "оцінка чистоти",
    "host_years": "стаж хоста", "is_superhost": "суперхост", "has_dishwasher": "посудомийна машина", "municipality": "муніципалітет",
}

# Висновки в тексті спираються на ці факти. Якщо дані зміняться, збірка зупиниться, а не збреше.
BASELINE = "Бейзлайн (медіана району і типу)"
ENSEMBLE = "Ансамбль XGBoost + LightGBM"
test, cv, train = model["test"], model["cv"], model["train"]
assert model["best_model"] == ENSEMBLE
assert test[ENSEMBLE]["MAPE"] < test["Ridge"]["MAPE"] < test[BASELINE]["MAPE"]
assert test["Random Forest"]["MAPE"] > test["XGBoost"]["MAPE"]
assert model["leakage_check"]["random_kfold"]["MAPE"] < model["leakage_check"]["group_kfold"]["MAPE"]
assert 85 <= model["interval"]["test_coverage_pct"] <= 95
assert importance.feature.iloc[0] == "room_type"
assert all(c["ok"] for c in checks)
assert cleaning["quote_currency"].get("EUR", 0) > 20000 and set(cleaning["quote_currency"]) <= {"EUR", "NaN", "null"}


def num(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def money(value):
    return f"{value:,.0f}".replace(",", " ")


class Report:
    def __init__(self, sample_path):
        self.doc = Document(sample_path)
        self.body = self.doc.element.body
        children = list(self.body.iterchildren())
        self.table_template = copy.deepcopy(children[32])
        self.sect = children[-1]
        for el in children[27:-1]:
            self.body.remove(el)
        self.fig_no = 0
        self.table_no = 0
        self.first_after_title = True

    def _para(self, align=None, before=None, after=160, line=278, keep_next=False, left=None, hanging=None):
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
        self._para(None, before=120, after=120, keep_next=True).add_run(text).bold = True

    def bullet(self, text):
        self._runs(self._para(WD_ALIGN_PARAGRAPH.JUSTIFY, after=80, left=567, hanging=283), "- " + text)

    def figure(self, path, caption, width_cm=16.0):
        self.fig_no += 1
        p = self._para(WD_ALIGN_PARAGRAPH.CENTER, before=120, after=60, line=None, keep_next=True)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        self._para(WD_ALIGN_PARAGRAPH.CENTER, after=200).add_run(f"Рис.{self.fig_no} {caption}")

    def next_fig(self, offset=1):
        return f"рис.{self.fig_no + offset}"

    def next_table(self, offset=1):
        return f"таблиця {self.table_no + offset}"

    def table(self, title, headers, rows, widths_cm):
        self.table_no += 1
        self._para(None, before=120, after=80, keep_next=True).add_run(f"Таблиця {self.table_no}. {title}")
        table = copy.deepcopy(self.table_template)
        tr_list = table.findall(qn("w:tr"))
        head_tr, body_tr = tr_list[0], tr_list[1]
        for tr in tr_list:
            table.remove(tr)
        grid = table.find(qn("w:tblGrid"))
        for col in list(grid):
            grid.remove(col)
        widths = [int(w * 567) for w in widths_cm]
        for width in widths:
            col = OxmlElement("w:gridCol")
            col.set(qn("w:w"), str(width))
            grid.append(col)
        tbl_w = table.find(qn("w:tblPr")).find(qn("w:tblW"))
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

        table.append(build_row(head_tr, headers, True))
        for row in rows:
            table.append(build_row(body_tr, row, False))
        self.sect.addprevious(table)
        self._para(None, after=60).paragraph_format.space_after = Pt(3)

    def set_title_page(self):
        # Номери абзаців титульної сторінки в шаблоні.
        fields = {11: TOPIC, 17: "Виконала:", 18: "студентка групи ФеІ-46", 19: "Гупалюк Ольга", 26: "Львів - 2026"}
        for index, new in fields.items():
            p = self.doc.paragraphs[index]
            p.runs[0].text = new
            for run in p.runs[1:]:
                run.text = ""
        props = self.doc.core_properties
        props.author = props.last_modified_by = "Гупалюк Ольга"
        props.title = TOPIC
        props.comments = ""
        props.created = props.modified = datetime(2026, 11, 5, 12, 0)
        props.revision = 1

    def drop_unused_images(self):
        """Прибирає зображення шаблону, на які більше немає посилань у тексті документа."""
        used = set(re.findall(r'r:(?:embed|link|id)="(rId\d+)"', self.doc.element.xml))
        rels = self.doc.part.rels
        for rel_id in [k for k, rel in rels.items() if rel.reltype.endswith("/image") and k not in used]:
            del rels[rel_id]


def write(r: Report):
    price = eda["price"]
    best = test[ENSEMBLE]
    leak = model["leakage_check"]
    interval = model["interval"]
    low_factor, high_factor = math.exp(interval["low"]), math.exp(interval["high"])
    room = {row["name"]: row for row in eda["room_types"]}
    kruskal = eda["kruskal"]
    spearman = eda["spearman_price"]
    months = {row["month"]: row for row in eda["checkin_months"]}
    segments = {row["segment"]: row for row in model["segments"]}
    strong = {(p["a"], p["b"]): p["r"] for p in eda["strong_pairs"]}

    r.text("**Мета роботи:** побудувати систему оцінки ціни короткострокової оренди житла в Лісабоні за характеристиками "
           "об'єкта: дослідити дані, порівняти моделі на основі дерев рішень (Random Forest, XGBoost, LightGBM та їх ансамбль), "
           "обрати найкращу й розгорнути її як сервіс на Flask і Streamlit у контейнерах Docker.")
    r.center("Результат виконання")

    r.heading("1. Опис набору даних")
    r.text(f"Використано знімок оголошень Лісабона та передмість від 19 вересня 2026 року з проєкту Inside Airbnb (ліцензія "
           f"CC BY 4.0). Дані про Airbnb входять до переліку джерел методички для Проєкту 1. Файл містить "
           f"{money(cleaning['raw_rows'])} оголошень і {cleaning['raw_columns']} колонок, з яких {cleaning['empty_columns']} "
           f"повністю порожні. У колонці ціни стоїть знак $, але це не долари: у самих котируваннях валютою вказано EUR, тому "
           f"далі всі ціни наведено в євро. Основні колонки після підготовки наведено в таблиці 1.")
    r.table("Основні колонки після підготовки", ["Колонка", "Опис", "Тип"], [
        ["price_eur", "ціна за ніч, євро (цільова змінна)", "числова"],
        ["room_type", "тип житла (4 значення)", "категоріальна"],
        ["property_type", "вид об'єкта", "категоріальна"],
        ["neighbourhood", f"район, усього значень: {eda['neighbourhoods']}", "категоріальна"],
        ["municipality", f"муніципалітет, усього значень: {eda['municipalities']}", "категоріальна"],
        ["latitude, longitude", "координати", "числові"],
        ["accommodates, bedrooms, beds, bathrooms", "гості, спальні, ліжка, ванні кімнати", "числові"],
        ["minimum_nights", "мінімальна кількість ночей", "числова"],
        ["number_of_reviews, review_scores_*", "кількість відгуків і оцінки гостей", "числові"],
        ["host_years, host_listings, is_superhost", "стаж, оголошення і статус хоста", "числові"],
        ["checkin_month, quote_nights", "місяць заїзду і кількість ночей у котируванні", "числові"],
        ["has_ac, has_pool, has_elevator та інші", "зручності, виділені зі списку", "двійкові"],
    ], [6.6, 7.4, 2.7])

    r.heading("2. Якість даних")
    r.text(f"Ціна відсутня в {num(cleaning['missing_price_pct'])}% оголошень. Частка пропусків у ліжках, спальнях і ванних кімнатах "
           f"становить менше 2%, а в оцінках гостей після очищення {num(eda['missing_pct']['review_scores_rating'])}%: це переважно "
           f"оголошення без відгуків, тому такі пропуски заповнено медіаною з окремою ознакою пропуску. Кроки очищення наведено нижче "
           f"({r.next_table()}). Межі ціни взято, щоб прибрати явні помилки (максимум у файлі {money(cleaning['raw_price_max'])} євро за ніч). "
           f"У назвах {cleaning['unique_names_fixed']} районів вихідний файл втратив літери з діакритикою (наприклад, «Misericrdia»), тому "
           f"назви відновлено (для {money(cleaning['names_fixed'])} оголошень).")
    r.table("Очищення даних", ["Крок", "Видалено рядків"], [
        ["Немає ціни", money(cleaning["removed_no_price"])],
        ["Ціна поза межами 20-1000 євро", money(cleaning["removed_price_out_of_range"])],
        ["Мінімальний термін понад 30 ночей", money(cleaning["removed_long_minimum_stay"])],
        ["Котирування на 28 ночей і більше (місячні знижки)", money(cleaning["removed_long_quote"])],
        ["Залишилось оголошень", money(cleaning["final_rows"])],
    ], [12.5, 4.2])
    r.text(f"**Концентрація хостів.** Оголошення належать {money(cleaning['final_hosts'])} хостам, а найбільший хост у файлі має "
           f"{cleaning['max_host_listings']} оголошень. Схожі квартири одного хоста мають схожі ціни, тому під час розбиття всі "
           f"оголошення хоста потрапляють або в навчальну, або в тестову вибірку.")
    r.text(f"**Дати заїзду.** Ціна в файлі прив'язана до конкретних дат, і {num(eda['checkin_autumn_share_pct'])}% оголошень мають заїзд "
           f"у вересні або жовтні 2026 року. Медіанна ціна залежить від місяця (вересень {money(months[9]['median'])}, жовтень "
           f"{money(months[10]['median'])}, листопад {money(months[11]['median'])} євро), тому місяць заїзду додано до ознак. Зимові та "
           f"весняні місяці представлені слабко, тому для них оцінка менш надійна.")

    r.heading("3. Цільова змінна")
    r.text(f"Медіанна ціна становить {money(price['50%'])} євро за ніч, середня {money(price['mean'])} євро, половина оголошень "
           f"лежить у межах {money(price['25%'])}-{money(price['75%'])} євро. Розподіл сильно скошений праворуч (коефіцієнт асиметрії "
           f"{num(eda['price_skew'], 2)}), а після логарифмування майже симетричний ({num(eda['log_price_skew'], 2)}), див. {r.next_fig()}. "
           f"Тому моделі навчаються на логарифмі ціни, а метрики рахуються в євро.")
    r.figure(FIGURES / "price_distribution.png", "Розподіл ціни за ніч і її логарифма")

    r.heading("4. Розподіли та викиди")
    out = eda["outliers_iqr_pct"]
    r.text(f"За правилом 1,5 × IQR викидами є {num(out['price_eur'])}% цін, {num(out['bedrooms'])}% значень кількості спалень і "
           f"{num(out['number_of_reviews'])}% значень кількості відгуків. Це переважно справжні великі або популярні об'єкти, тому після "
           f"очищення вони лишаються у вибірці: моделі на деревах стійкі до викидів у ознаках, а логарифм зменшує вплив дорогого житла.")

    r.heading("5. Зв'язок категоріальних ознак із ціною")
    r.text(f"Критерій Краскела-Волліса підтверджує значущий зв'язок ціни з типом житла (H = {money(kruskal['room_type']['H'])}), видом об'єкта "
           f"(H = {money(kruskal['property_type']['H'])}), районом (H = {money(kruskal['neighbourhood']['H'])}) і муніципалітетом "
           f"(H = {money(kruskal['municipality']['H'])}), усі p < 0,001. Групи менші за 30 оголошень у тесті не враховано. Найбільше ціну "
           f"визначає тип житла ({r.next_fig()}, {r.next_table()}).")
    r.figure(FIGURES / "price_by_room_type.png", "Ціна за типом житла", 14)
    r.table("Ціна за типом житла", ["Тип житла", "Оголошень", "Медіанна ціна, євро"],
            [[row["name"], money(row["n"]), money(row["median"])] for row in eda["room_types"]], [7, 4, 5.7])
    r.text(f"Найдорожчі райони (від 100 оголошень) показано на {r.next_fig()}: це центр Лісабона і курортні Кашкайш та Ешторіл. На карті "
           f"({r.next_fig(2)}) видно, що дорогі оголошення зосереджені не лише в центрі, а й уздовж узбережжя. Тому однієї відстані до центру "
           f"недостатньо, і в моделі лишено також координати та район.")
    r.figure(FIGURES / "price_by_neighbourhood.png", "Медіанна ціна за районами", 15)
    r.figure(FIGURES / "price_map.png", "Карта цін (кожна точка це оголошення, колір показує ціну)", 13)

    r.heading("6. Зв'язок числових ознак і зручностей із ціною")
    r.text(f"Коефіцієнт Спірмена найвищий у кількості гостей ({num(spearman['Гостей'], 2)}), спалень ({num(spearman['Спалень'], 2)}) і ліжок "
           f"({num(spearman['Ліжок'], 2)}), див. {r.next_fig()}. Слабший зв'язок мають ванні кімнати ({num(spearman['Ванних'], 2)}), кількість "
           f"зручностей ({num(spearman['Зручностей'], 2)}) і рейтинг ({num(spearman['Рейтинг'], 2)}). Відстань до центру має слабкий зв'язок "
           f"({num(spearman['До центру'], 2)}), а кількість відгуків і оголошень хоста майже не пов'язані з ціною напряму.")
    r.figure(FIGURES / "price_by_guests.png", "Ціна залежно від кількості гостей", 14)
    r.text(f"Майже всі зручності пов'язані з вищою ціною ({r.next_table()}; критерій Манна-Вітні, усі p < 0,001). Це не обов'язково їхній "
           f"власний внесок: посудомийна машина частіше трапляється у великих і дорогих квартирах. Самостійний внесок ознак оцінює важливість "
           f"у розділі 11.")
    r.table("Медіанна ціна залежно від зручностей, євро", ["Зручність", "Частка оголошень, %", "Є", "Немає"],
            [[row["feature"], num(row["share_pct"]), money(row["median_yes"]), money(row["median_no"])] for row in eda["amenities"]],
            [7.2, 4.5, 2.5, 2.5])

    r.heading("7. Кореляції")
    r.figure(FIGURES / "correlation.png", "Кореляційна матриця Спірмена", 12.5)
    r.text(f"Сильно пов'язані гості і ліжка ({num(strong[('Гостей', 'Ліжок')], 2)}), гості і спальні ({num(strong[('Гостей', 'Спалень')], 2)}), "
           f"спальні і ліжка ({num(strong[('Спалень', 'Ліжок')], 2)}). Для Ridge це може робити коефіцієнти нестійкими, а моделям на деревах "
           f"прогнозувати не заважає, хоча важливість ділиться між такими ознаками.")

    r.heading("8. Інженерія ознак")
    r.text(f"Кількість ознак на вході моделі: {model['n_features_input']} ({r.next_table()}). **Поля, пов'язані з ціною, виключено:** котирування "
           f"(price_quote_*), оцінка доходу і завантаженості (estimated_revenue_l365d, estimated_occupancy_l365d), а також оцінка «ціна-якість» "
           f"(review_scores_value). Інакше модель фактично знала б відповідь. Виключено також доступність календаря, бо вона сама залежить від ціни.")
    r.table("Ознаки моделі", ["Група", "Ознаки"], [
        ["Розмір", "гості, спальні, ліжка, ванні кімнати, спільна ванна; ліжок, спалень і ванних на гостя (похідні)"],
        ["Розташування", "широта, довгота, відстань до центру (похідна), район, муніципалітет"],
        ["Тип", "тип житла, вид об'єкта"],
        ["Умови", "мінімум ночей, місяць заїзду, ночей у котируванні"],
        ["Хост", "стаж, кількість оголошень, суперхост, наявність ліцензії"],
        ["Відгуки", "кількість відгуків, рейтинг, оцінки розташування і чистоти"],
        ["Зручності", "кількість зручностей і 13 окремих ознак (кондиціонер, басейн, ліфт, вид на море тощо)"],
    ], [3.5, 13.2])

    r.heading("9. Моделі")
    r.text(f"Виконання відповідає алгоритму Проєкту 1 методички. Дані розбито на навчальну ({money(model['train_rows'])} оголошень) і тестову "
           f"({money(model['test_rows'])}) вибірки за хостами. Попередня обробка: заповнення пропусків, масштабування StandardScaler (на дерева не "
           f"впливає, потрібне для Ridge), кодування one-hot для категорій (значення, що трапляються рідше 30 разів, об'єднуються). Порівнювались:")
    r.bullet("**Бейзлайн:** медіанна ціна в тому самому районі для того самого типу житла. Це нижня межа: складніша модель має бути кращою.")
    r.bullet("**Ridge:** лінійна регресія з регуляризацією.")
    r.bullet("**Random Forest:** багато незалежних дерев на випадкових підвибірках, прогнози усереднюються (bagging).")
    r.bullet("**XGBoost:** дерева будуються послідовно, кожне виправляє помилки попередніх (gradient boosting), дерево росте по рівнях.")
    r.bullet("**LightGBM:** теж бустинг, але дерево росте по листках, а значення ознак групуються в гістограми, тому навчання швидше.")
    r.bullet(f"**Ансамбль XGBoost + LightGBM:** зважене середнє прогнозів. Ваги обернено пропорційні похибці на крос-валідації і майже "
             f"рівні, бо похибки моделей близькі (обидві приблизно {num(model['ensemble_weights']['xgboost'], 2)}).")
    iterations = model["search_iterations"]
    r.text(f"Гіперпараметри підібрано через RandomizedSearchCV: {iterations['Random Forest']} варіантів для Random Forest і по "
           f"{iterations['XGBoost']} для XGBoost та LightGBM, крос-валідація GroupKFold на 5 частин за хостами ({r.next_table()}).")
    params = model["best_params"]
    r.table("Найкращі гіперпараметри", ["Модель", "Значення"], [
        ["Random Forest", ", ".join(f"{k} = {v}" for k, v in params["Random Forest"].items())],
        ["XGBoost", ", ".join(f"{k} = {v}" for k, v in params["XGBoost"].items())],
        ["LightGBM", ", ".join(f"{k} = {v}" for k, v in params["LightGBM"].items())],
    ], [3.5, 13.2])

    r.heading("10. Результати моделей")
    order = sorted(test, key=lambda n: -test[n]["MAPE"])
    r.table("Якість на тестовій вибірці", ["Модель", "MAE, євро", "MAPE, %", "Медіанна похибка, %", "R²", "R² (логарифм)", "У межах 20%, %"],
            [[n, num(test[n]["MAE"]), num(test[n]["MAPE"]), num(test[n]["MedAPE"]), num(test[n]["R2"], 3), num(test[n]["R2_log"], 3), num(test[n]["within_20"])] for n in order],
            [5.2, 1.7, 1.6, 2.3, 1.5, 2.1, 2.3])
    r.figure(FIGURES / "model_comparison.png", "Похибка моделей на тестовій вибірці", 14.5)
    r.text(f"Модель обрано за крос-валідацією, а не за тестом: найнижчий MAE має ансамбль ({num(cv[ENSEMBLE]['MAE'], 2)} євро проти "
           f"{num(cv['XGBoost']['MAE'], 2)} у XGBoost і {num(cv['LightGBM']['MAE'], 2)} у LightGBM). На тесті він дає MAE {num(best['MAE'])} євро, "
           f"MAPE {num(best['MAPE'])}%, медіанну похибку {num(best['MedAPE'])}% і R² у логарифмі {num(best['R2_log'], 2)}. Це значно краще за "
           f"бейзлайн (MAPE {num(test[BASELINE]['MAPE'])}%) і Ridge ({num(test['Ridge']['MAPE'])}%). Різниця між XGBoost, LightGBM і ансамблем дуже "
           f"мала, тому практично вони рівноцінні. Random Forest поступається бустингу ({num(test['Random Forest']['MAPE'])}%).")
    r.text(f"**Перенавчання.** R² у логарифмі на навчальних даних і на тесті: Random Forest {num(train['Random Forest']['R2_log'], 2)} і "
           f"{num(test['Random Forest']['R2_log'], 2)}, XGBoost {num(train['XGBoost']['R2_log'], 2)} і {num(test['XGBoost']['R2_log'], 2)}, LightGBM "
           f"{num(train['LightGBM']['R2_log'], 2)} і {num(test['LightGBM']['R2_log'], 2)}. Перенавчання є в усіх моделях на деревах, найбільше в Random "
           f"Forest, але якість на тесті близька до крос-валідації, тому оцінці можна довіряти.")
    r.text(f"**Перевірка на витік.** Якщо розбивати випадково, а не за хостами, MAPE для LightGBM на крос-валідації становив би "
           f"{num(leak['random_kfold']['MAPE'])}% замість {num(leak['group_kfold']['MAPE'])}%, тобто результат виглядав би кращим, ніж є насправді.")
    r.figure(FIGURES / "pred_vs_actual.png", "Прогноз проти фактичної ціни на тестовій вибірці (логарифмічні осі)", 10.5)
    r.text(f"**Діапазон ціни.** Сервіс показує не стале значення впевненості, як у прикладі методички, а 90% діапазон, побудований на реальних похибках "
           f"крос-валідації: приблизно від {num(low_factor, 2)} до {num(high_factor, 2)} оцінки. На тесті в нього потрапило "
           f"{num(interval['test_coverage_pct'])}% оголошень, що відповідає заявленим 90%.")
    r.figure(FIGURES / "error_distribution.png", "Розподіл відносної похибки на тестовій вибірці", 14)

    r.heading("11. Важливість ознак і похибки за сегментами")
    r.text(f"Важливість визначено перестановкою на тестовій вибірці для LightGBM ({r.next_fig()}). Найбільше точність падає без типу житла, кількості гостей, "
           f"спалень і ванних кімнат. Важливість розташування розподілена між кількома ознаками (відстань, координати, район, оцінка розташування), тому кожна "
           f"окремо виглядає меншою, ніж вплив місця загалом. Те саме стосується пов'язаних ознак розміру.")
    r.figure(FIGURES / "feature_importance.png", "Важливість ознак (перестановка, LightGBM)", 15)
    r.table("Похибка за сегментами", ["Сегмент", "Оголошень", "MAE, євро", "MAPE, %", "Медіанна похибка, %"],
            [[row["segment"], money(row["n"]), num(row["MAE"]), num(row["MAPE"]), num(row["MedAPE"])] for row in model["segments"]],
            [5.7, 2.5, 2.5, 2.2, 3.8])
    r.text(f"Модель найточніша для середнього сегмента 100-250 євро (MAPE {num(segments['100-250 євро']['MAPE'])}%). Для дорогого житла від 250 євро помилка в "
           f"євро значно більша (MAE {num(segments['від 250 євро']['MAE'])} євро). Для готельних номерів і спільних кімнат оцінка ненадійна (MAPE "
           f"{num(segments['Готельний номер']['MAPE'])}% і {num(segments['Спільна кімната']['MAPE'])}%), бо таких оголошень мало.")

    r.heading("12. Архітектура сервісу")
    r.text(f"Сервіс побудовано за docker-compose із методички ({r.next_table()}). Python 3.12 узято замість застарілого 3.9 із прикладу, а замість S3 модель "
           f"зберігається в томі Docker. Окремі сервіси ознак і даних зі схеми методички не виділялись, бо для одного застосунку це зайве: формування ознак "
           f"винесено в спільний модуль ml/features.py, який використовують і навчання, і API.")
    r.table("Контейнери сервісу", ["Контейнер", "Призначення", "Порт"], [
        ["nginx", "єдина точка входу, маршрутизація до інтерфейсу і API (/api/)", "80"],
        ["flask-api", "REST API на Flask і Gunicorn", "5000"],
        ["streamlit-ui", "веб-інтерфейс", "8501"],
        ["redis", "кеш відповідей API на 1 годину", "внутрішній"],
        ["mongo", "журнал запитів до моделі", "внутрішній"],
        ["trainer", "очищення, EDA, навчання моделей (запускається окремо)", "-"],
    ], [3.2, 10.5, 3])
    r.figure(SHOTS / "terminal_compose_ps.png", "Запущені контейнери (docker compose ps)")
    r.table("Маршрути REST API", ["Маршрут", "Призначення"], [
        ["GET /health", "стан сервісу, Redis, MongoDB і моделі"],
        ["GET /metadata", "допустимі райони, типи житла і види об'єктів"],
        ["GET /stats/summary", "результати EDA і порівняння моделей"],
        ["POST /predict/price", "оцінка ціни, діапазон і перевірка ціни з оголошення"],
        ["GET /monitoring/recent", "останні записи журналу з MongoDB"],
    ], [5.5, 11.2])
    r.text(f"Приклад запиту і відповіді наведено на {r.next_fig()}.")
    r.figure(SHOTS / "api_predict.png", "Запит до API і його відповідь (POST /predict/price)", 11.5)

    r.heading("13. Інтерфейс застосунку")
    r.text(f"Веб-інтерфейс CasaLisboa на Streamlit має бічну панель зі станом сервісу, кешу Redis і метриками обраного ансамблю, а також чотири вкладки. "
           f"**Вкладка «Калькулятор оренди»** містить форму з параметрами житла, локацією, сезоном заїзду та зручностями. "
           f"Після натискання кнопки розрахунку праворуч показуються справедлива ринкова оцінка за ніч, 90% довірчий коридор, висновок щодо заявленої ціни з оголошення "
           f"та час відповіді з позначкою кешу ({r.next_fig()}). Дані про джерело Inside Airbnb вказано в шапці сторінки.")
    r.figure(SHOTS / "ui_estimate.png", "Вкладка «Калькулятор оренди» веб-застосунку CasaLisboa у браузері", 15.5)
    r.text(f"**Вкладка «Ринок та райони»** показує зведені показники EDA, найдорожчі райони за медіанною ціною та вплив типу житла і зручностей ({r.next_fig()}). "
           f"**Вкладка «Якість моделей»** містить діаграму порівняння моделей, таблицю метрик на відкладеному тесті й аналіз похибки за ціновими сегментами "
           f"({r.next_fig(2)}). **Вкладка «Моніторинг сервісу»** відображає стан інфраструктури (Flask API, Redis, MongoDB) і журнал останніх запитів, де видно "
           f"відповіді з кешу Redis ({r.next_fig(3)}).")
    r.figure(SHOTS / "ui_eda.png", "Вкладка «Ринок та райони» у браузері", 15.5)
    r.figure(SHOTS / "ui_models.png", "Вкладка «Якість моделей» у браузері", 15.5)
    r.figure(SHOTS / "ui_monitoring.png", "Вкладка «Моніторинг сервісу» у браузері", 15.5)

    r.heading("14. Тестування")
    passed = re.findall(r"(\d+) passed", pytest_tail)[-1]
    assert "failed" not in pytest_tail.splitlines()[-1] if pytest_tail.splitlines() else True
    cache_check = next(c for c in checks if "кешу Redis" in c["check"] and "Повторний" in c["check"])
    r.text(f"Модульні тести (pytest) запущено в контейнері flask-api: пройдено {passed} із {passed}. Вони покривають перевірку вхідних даних, коди помилок, "
           f"правдоподібність прогнозів (більше житло дорожче, кімната дешевша за ціле житло), відсутність полів ціни серед ознак і похідні ознаки. Наскрізна "
           f"перевірка працюючої системи через nginx (scripts/selfcheck.py) пройшла {len(checks)} із {len(checks)} перевірок ({r.next_table()}). Зокрема, відповідь "
           f"із кешу Redis значно швидша: {cache_check['detail'].replace('.', ',')}.")
    r.table("Наскрізна перевірка сервісу", ["Перевірка", "Результат"], [[c["check"], "пройдено"] for c in checks], [13.7, 3])

    r.heading("15. Відповідність завданню та обмеження")
    r.table("Відповідність Проєкту 1 методички", ["Вимога", "Стан"], [
        ["Завантаження, інженерія ознак, розбиття, масштабування", "виконано"],
        ["Random Forest, XGBoost, LightGBM", "виконано"],
        ["Ансамбль XGBoost + LightGBM", "виконано, це обрана модель"],
        ["Важливість ознак, підбір гіперпараметрів, крос-валідація", "виконано"],
        ["Flask API, Gunicorn, Dockerfile, docker-compose", "виконано"],
        ["Інтерфейс Streamlit", "виконано"],
        ["Точність 5-7%", f"не досягнуто: MAPE {num(best['MAPE'])}%, медіанна похибка {num(best['MedAPE'])}%"],
    ], [10.7, 6])
    r.bullet("Це ціна короткострокової оренди, а не продажу, тому результат не є оцінкою ринкової вартості нерухомості.")
    r.bullet("Це ціни оголошень на конкретні дати, а не фактично отримані суми, і вони переважно стосуються вересня і жовтня 2026 року.")
    r.bullet("Модель не бачить фотографій і стану житла, а координати Airbnb є приблизними. Імовірно, частково через це похибка лишається вищою "
             "за орієнтир методички, який до того ж сформульовано для оцінки ринкової вартості, а не ціни за ніч.")
    r.bullet("Зв'язок ознаки з ціною не означає, що саме ця ознака є причиною вищої ціни.")

    p = r._para(WD_ALIGN_PARAGRAPH.JUSTIFY, before=200)
    r._runs(p, f"**Висновок:** під час виконання проєкту очищено {money(cleaning['raw_rows'])} оголошень Лісабона, лишилось {money(cleaning['final_rows'])}. "
               f"Найбільше на ціну впливають тип житла, кількість гостей, спалень і ванних кімнат та розташування. Порівняно Random Forest, XGBoost, LightGBM і їх "
               f"ансамбль: за крос-валідацією обрано ансамбль XGBoost + LightGBM з MAE {num(best['MAE'])} євро, MAPE {num(best['MAPE'])}% і R² у логарифмі "
               f"{num(best['R2_log'], 2)} на тесті. Це значно краще за бейзлайн (MAPE {num(test[BASELINE]['MAPE'])}%), але не досягає орієнтиру методички 5-7%: половина "
               f"оцінок помиляється менш ніж на {num(best['MedAPE'])}%, чого достатньо для орієнтовної перевірки ціни, але не для точної оцінки. Важливо, що оголошення одного "
               f"хоста не змішувались між вибірками: без цього результат виглядав би кращим на {num(round(leak['group_kfold']['MAPE'], 1) - round(leak['random_kfold']['MAPE'], 1))} відсоткового пункта. "
               f"Модель розгорнуто в Docker (nginx, Flask, Streamlit, Redis, MongoDB), а 90% діапазон ціни підтверджено на тесті ({num(interval['test_coverage_pct'])}%). "
               f"Найперспективніші напрями розвитку: дані за весь рік для врахування сезонності, ознаки з фотографій і текстів оголошень.")

    r.heading("Список використаних джерел")
    sources = [
        "Павлишенко Б.М. Проєкт з розробки системи аналізу даних: навчальні матеріали.",
        "Inside Airbnb. Get the Data (знімок Lisbon, 19.09.2026, ліцензія CC BY 4.0). URL: https://insideairbnb.com/get-the-data/",
        "scikit-learn. URL: https://scikit-learn.org/",
        "XGBoost. URL: https://xgboost.readthedocs.io/",
        "LightGBM. URL: https://lightgbm.readthedocs.io/",
        "Flask. URL: https://flask.palletsprojects.com/",
        "Streamlit. URL: https://docs.streamlit.io/",
        "Docker. URL: https://docs.docker.com/",
    ]
    for i, source in enumerate(sources, 1):
        r._para(None, after=60, left=426, hanging=426).add_run(f"{i}. {source}")


def audit(path):
    """Перевіряє титульну сторінку і властивості готового файлу."""
    doc = Document(path)
    props = doc.core_properties
    title_lines = [p.text.strip() for p in doc.paragraphs[:27]]
    for required in ("Міністерство освіти і науки України", "Львівський національний університет імені Івана Франка",
                     "Кафедра системного проєктування", TOPIC, "Виконала:", "студентка групи ФеІ-46", "Гупалюк Ольга",
                     "Перевірив:", "Проф. Павлишенко Б.М.", "Львів - 2026"):
        assert required in title_lines, f"На титульній сторінці немає рядка: {required}"
    assert props.author == "Гупалюк Ольга" and props.last_modified_by == "Гупалюк Ольга"
    all_texts = [p.text for p in doc.paragraphs] + [c.text for t in doc.tables for r in t.rows for c in r.cells]
    joined = "\n".join(all_texts)
    for forbidden, name in (("`", "backtick"), ("\u2014", "em-dash"), ("\u2013", "en-dash"), ("\u2011", "nb-hyphen"), ("\u2212", "minus")):
        assert forbidden not in joined, f"Знайдено заборонений символ {name}: {forbidden!r}"
    print("Перевірка пройдена. Рисунків:", len(doc.inline_shapes), "| таблиць:", len(doc.tables))


def main():
    sample, target = sys.argv[1], sys.argv[2]
    report = Report(sample)
    report.set_title_page()
    write(report)
    report.drop_unused_images()
    report.doc.save(target)
    audit(target)
    print("Збережено:", target)


if __name__ == "__main__":
    main()
