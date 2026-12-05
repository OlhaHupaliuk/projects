#!/bin/sh
# Повний цикл: завантаження, очищення, EDA, навчання моделей, рисунки.
set -e
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/run_eda.py
python scripts/train_models.py
python scripts/make_result_figures.py
