SHELL := /bin/bash

.PHONY: up down build rebuild ps logs airflow mlflow reset flow report

up:
	docker compose up -d

down:
	docker compose down

build:
	docker compose build

rebuild:
	docker compose build --no-cache

ps:
	docker compose ps

logs:
	docker compose logs -f --tail=200

reset:
	rm -rf ./data ./reports ./mlruns ./logs ./models || true
	mkdir -p ./data ./reports ./mlruns ./logs ./models

flow:
	@echo "Open Airflow UI and trigger: ingest_eda_prep -> automl_train -> retrain_stage2"
	@echo "Airflow UI: http://localhost:8080"

report:
	docker compose exec -T airflow-worker python /opt/airflow/src/utils/make_report.py || \
	docker compose exec -T airflow-scheduler python /opt/airflow/src/utils/make_report.py || \
	docker compose exec -T airflow-webserver python /opt/airflow/src/utils/make_report.py