"""REST API: ``uvicorn safetyai.api:app --reload`` then open http://127.0.0.1:8000/docs"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from safetyai import __version__
from safetyai.config import MAINTENANCE_MODEL_PATH, PPE_WEIGHTS_PATH

app = FastAPI(
    title="SafetyAI API",
    version=__version__,
    description="Industrial safety AI: predictive maintenance and PPE compliance detection.",
)


class SensorIn(BaseModel):
    type: Literal["L", "M", "H"] = Field(description="Product quality variant")
    air_temp_k: float = Field(ge=250, le=350, examples=[298.1])
    process_temp_k: float = Field(ge=250, le=360, examples=[308.6])
    rpm: float = Field(gt=0, le=5000, examples=[1551])
    torque_nm: float = Field(ge=0, le=150, examples=[42.8])
    tool_wear_min: float = Field(ge=0, le=400, examples=[108])


@lru_cache(maxsize=1)
def maintenance_predictor():
    from safetyai.maintenance.predict import MaintenancePredictor

    if not MAINTENANCE_MODEL_PATH.exists():
        raise HTTPException(503, "Maintenance model not trained: run `make train-maintenance`")
    return MaintenancePredictor(MAINTENANCE_MODEL_PATH)


@lru_cache(maxsize=1)
def ppe_detector():
    if not PPE_WEIGHTS_PATH.exists():
        raise HTTPException(503, "PPE weights not found: run `make train-ppe`")
    from safetyai.vision.detect import PPEDetector

    return PPEDetector(PPE_WEIGHTS_PATH)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "maintenance_model": MAINTENANCE_MODEL_PATH.exists(),
        "ppe_model": PPE_WEIGHTS_PATH.exists(),
    }


@app.post("/maintenance/predict")
def predict_failure(reading: SensorIn) -> dict:
    from safetyai.maintenance.predict import SensorReading

    return maintenance_predictor().assess(SensorReading(**reading.model_dump())).to_dict()


@app.post("/ppe/check")
async def check_ppe(file: UploadFile = File(...), zone: str | None = Query(None)) -> dict:
    import cv2

    data = np.frombuffer(await file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Upload a valid image (jpg/png)")
    detector = ppe_detector()
    try:
        report, _, dets = detector.check(image, zone)
    except KeyError as e:
        raise HTTPException(400, str(e)) from e
    out = report.to_dict()
    out["detections"] = [
        {"label": d.label, "confidence": round(d.confidence, 3), "box": d.box} for d in dets
    ]
    return out
