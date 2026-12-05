FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY trainer/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY ml ml
COPY scripts scripts
COPY tests tests

CMD ["sh", "scripts/run_pipeline.sh"]
