export MLFLOW_TRACKING_URI ?= http://127.0.0.1:5050
export MLFLOW_DISABLE_AGENT_HINT = 1
MODEL ?= models:/cervix-type@champion

.PHONY: install data mlflow notebook serve api check

install:
	uv sync

data:
	uv run kaggle datasets download ofriharel/224-224-cervical-cancer-screening -p data --unzip

mlflow:
	uv run mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5050

notebook:
	uv run jupyter lab notebooks/

serve:
	uv run mlflow models serve -m "$(MODEL)" --port 5051 --env-manager local

api:
	uv run uvicorn backend.app:app --port 8000 --reload

check:
	uv run python check.py
