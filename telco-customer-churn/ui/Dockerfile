FROM python:3.11-slim

WORKDIR /app

COPY ui/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit/ /app/.streamlit/
COPY data/processed/ /app/data/processed/
COPY reports/figures/ /app/reports/figures/
COPY ui/ /app/ui/

ENV PYTHONPATH=/app
EXPOSE 8501

CMD ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
