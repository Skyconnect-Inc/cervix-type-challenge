"""Checks that every piece is wired together. Passing it does not mean the work is good."""
import os
import sys
from pathlib import Path

import httpx
from mlflow import MlflowClient

from cervix.contract import CLASSES, MODEL_ALIAS, MODEL_NAME, encode_image

TRACKING = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
MODEL_SERVER = os.getenv("MODEL_SERVER_URL", "http://127.0.0.1:5051")
API = os.getenv("API_URL", "http://127.0.0.1:8000")

failures = 0


def check(name, fn):
    global failures
    try:
        fn()
        print(f"PASS  {name}")
    except Exception as e:
        failures += 1
        print(f"FAIL  {name}\n      {type(e).__name__}: {e}")


sample = next(Path("data").rglob("Type_1/*.jpg"), None)
if sample is None:
    sys.exit("No images under data/. Run `make data` first.")
image_bytes = sample.read_bytes()
client = MlflowClient(TRACKING)
state = {}


def champion_exists():
    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["version"] = mv


def run_has_metric_and_plot():
    run_id = state["version"].run_id
    metrics = client.get_run(run_id).data.metrics
    assert "test_macro_f1" in metrics, f"run {run_id} has no test_macro_f1 metric"
    files = {f.path for f in client.list_artifacts(run_id)}
    assert "confusion_matrix.png" in files, f"run {run_id} has no confusion_matrix.png artifact"


def model_server_answers():
    r = httpx.post(f"{MODEL_SERVER}/invocations",
                   json={"dataframe_records": [{"image": encode_image(image_bytes)}]}, timeout=60)
    r.raise_for_status()
    row = r.json()["predictions"][0]
    assert set(CLASSES) <= set(row), f"expected keys {CLASSES}, got {list(row)}"
    total = sum(row[c] for c in CLASSES)
    assert abs(total - 1) < 1e-3, f"probabilities add up to {total}, not 1"


def api_predicts():
    r = httpx.post(f"{API}/predict", files={"file": (sample.name, image_bytes, "image/jpeg")}, timeout=60)
    r.raise_for_status()
    body = r.json()
    assert body["predicted_type"] in CLASSES, body
    assert set(body["probabilities"]) == set(CLASSES), body
    assert str(body["model"]["version"]) == str(state["version"].version), body["model"]


def api_rejects_junk():
    r = httpx.post(f"{API}/predict", files={"file": ("notes.txt", b"not an image", "text/plain")}, timeout=60)
    assert 400 <= r.status_code < 500, f"got {r.status_code}, expected a 4xx"


def api_describes_model():
    r = httpx.get(f"{API}/model", timeout=30)
    r.raise_for_status()
    body = r.json()
    assert str(body["version"]) == str(state["version"].version), body
    assert "test_macro_f1" in body["metrics"], body


check("MLflow has a champion model", champion_exists)
if "version" in state:
    check("champion run logged test_macro_f1 and confusion_matrix.png", run_has_metric_and_plot)
check("model server returns probabilities", model_server_answers)
check("POST /predict returns the agreed shape", api_predicts)
check("POST /predict refuses a file that is not an image", api_rejects_junk)
check("GET /model describes the champion", api_describes_model)

sys.exit(1 if failures else 0)
