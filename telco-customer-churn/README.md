# Прогнозування відтоку клієнтів телекомунікаційної компанії (Telco Customer Churn)

Проєкт 2 з курсу «Проєкт з розробки системи аналізу даних» (за методичкою напрямок №4: Аналіз відтоку клієнтів).
Виконала: студентка групи ФеІ-46 Гупалюк Ольга.

Сервіс аналізує поведінкові та тарифні характеристики абонентів, виявляє клієнтів із високим ризиком відтоку, оцінює потенційні фінансові втрати компанії та автоматично генерує персоналізовані retention-пропозиції для їх утримання.

Дані: [Telco Customer Churn Dataset (IBM / Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7 043 записи, 21 початкова ознака.

## Результати моделювання

На тестовій вибірці (1 409 клієнтів, 20% відкладеної вибірки):
- **Champion модель:** **XGBoost (також порівняно Random Forest, LightGBM, Ensemble RF+LGB+XGB і XGBoost + SMOTE)**
- **ROC-AUC:** **0.8478** (проти 0.5000 у випадкового бейзлайну)
- **PR-AUC (Average Precision):** **0.6635**
- **Точність (Accuracy):** **80.1%**
- **F1-Score (за оптимального порогу 0.34):** **0.6385** (Recall: 72.7%)
- **Найбільш впливові фактори відтоку:** тип контракту (`Month-to-month`), стаж користування (`tenure`), наявність оптоволоконного інтернету (`Fiber optic`), спосіб оплати (`Electronic check`) та рівень щомісячної плати (`MonthlyCharges`).

## Вимоги для запуску

- Docker Desktop із підтримкою Docker Compose
- Вільні порти 8080 (або 80), 5001 (Flask API) та 8502 (Streamlit UI)

Усі навчені моделі (`models/churn_model.joblib`), метадані та оброблені дані вже додані до проєкту, тому сервіс готовий до запуску без повторного навчання.

## Швидкий запуск через Docker Compose

```bash
docker compose up -d --build
```

- Веб-дашборд (Streamlit): [http://localhost:8502](http://localhost:8502) (або через Nginx: [http://localhost:8080](http://localhost:8080))
- REST API перевірка: [http://localhost:5001/health](http://localhost:5001/health) (або через Nginx: [http://localhost:8080/api/health](http://localhost:8080/api/health))
- Метадані та схема: [http://localhost:5001/metadata](http://localhost:5001/metadata)
- Зведена статистика та метрики: [http://localhost:5001/stats/summary](http://localhost:5001/stats/summary)

Зупинка сервісу:
```bash
docker compose down
```

## Приклад запиту до REST API

```bash
curl -X POST http://localhost:5001/predict/churn \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 179.0
  }'
```

### Приклад відповіді сервісу:
```json
{
  "churn_probability": 0.7421,
  "churn_prediction": true,
  "risk_level": "High",
  "monthly_charges": 89.5,
  "potential_annual_loss": 1074.0,
  "retention_recommendations": [
    "Запропонувати перехід на річний контракт зі знижкою 15% на абонплату",
    "Підключити безкоштовну преміальну технічну підтримку на 3 місяці",
    "Оптимізувати тариф: запропонувати спеціальний лояльний тариф або сімейний пакет",
    "Подарувати безкоштовний пакет кібербезпеки та батьківського контролю на 6 місяців"
  ],
  "threshold_used": 0.32
}
```

## Маршрути REST API

| Маршрут | Метод | Призначення |
|---|---|---|
| `/health` | `GET` | Стан сервісу та завантаження ML-моделі |
| `/metadata` | `GET` | Схема ознак, оптимальний поріг та допустимі значення |
| `/stats/summary` | `GET` | Результати EDA, частка відтоку, метрики моделей |
| `/predict/churn` | `POST` | Оцінка ймовірності відтоку клієнта, ризику та retention-рекомендацій |
| `/predict/batch` | `POST` | Пакетна оцінка масиву клієнтів та сумарних втрат |
| `/monitoring/recent` | `GET` | Журнал останніх скорингових запитів |

## Повторне навчання моделей

```bash
python scripts/prepare_data.py
python scripts/run_eda.py
python scripts/train_models.py
```

Або в контейнері:
```bash
docker compose --profile train run --rm trainer
```

## Тестування та самодіагностика

```bash
python -m pytest tests/ -v
python scripts/selfcheck.py
```

## Структура репозиторію

```text
api/            REST API на Flask та конфігурація Gunicorn
ui/             Інтерактивний дашборд на Streamlit згідно з лістингом 7 методички
ml/             Модуль інженерії ознак та бізнес-правил утримання клієнтів
data/raw/       Вихідний набір даних Telco-Customer-Churn.csv
data/processed/ Очищені дані, train/test вибірки та eda_summary.json
models/         Навчений серіалізований конвеєр (churn_model.joblib) і metadata.json
reports/        Аналітичні графіки (ROC, PR, Confusion Matrix, Feature Importance)
scripts/        Скрипти підготовки даних, EDA, навчання, самоперевірки та збірки звіту
tests/          Модульні та інтеграційні тести API
docker-compose.yml, nginx.conf
```
