import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from cervix.contract import CLASSES, MODEL_ALIAS, MODEL_NAME, encode_image

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://127.0.0.1:5051")

app = FastAPI(title="Cervix type")


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent.parent / "web" / "index.html")


@app.post("/predict")
async def predict(file: UploadFile):
    # TODO: send the image to the MLflow model server and return the response shape in README.md
    raise HTTPException(501, "not built yet")


@app.get("/model")
def model_info():
    # TODO: describe the champion model, using the MLflow tracking server
    raise HTTPException(501, "not built yet")
