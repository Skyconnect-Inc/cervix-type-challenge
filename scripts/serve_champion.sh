#!/bin/sh
# Waits until a champion model is registered, then serves it. Restart this service after moving the alias.
set -e
until python -c "from mlflow import MlflowClient; MlflowClient().get_model_version_by_alias('cervix-type', 'champion')" 2>/dev/null; do
  echo "waiting for a model with the champion alias in MLflow..."
  sleep 10
done
exec mlflow models serve -m "models:/cervix-type@champion" --host 0.0.0.0 --port 5051 --env-manager local
