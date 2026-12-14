# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""REST API: ``uvicorn safetyai.api:app --reload`` then open http://127.0.0.1:8000/docs"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from safetyai import __version__
from safetyai.config import MAINTENANCE_MODEL_PATH, PPE_WEIGHTS_PATH
from safetyai.events import DEFAULT_DB
from safetyai.uploads import (
    MAX_CSV_BYTES,
    MAX_IMAGE_BYTES,
    UploadError,
    decode_image,
    read_csv_limited,
)

INCIDENT_DB = DEFAULT_DB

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


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Read at most ``limit`` bytes; a larger upload is rejected (HTTP 413)."""
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File too large (limit {limit // (1024 * 1024)} MB)")
    return data


@app.post("/maintenance/predict-batch")
async def predict_failure_batch(file: UploadFile = File(...)) -> dict:
    """Score a CSV export of readings (AI4I or snake_case column names)."""
    import pandas as pd

    data = await read_limited(file, MAX_CSV_BYTES)
    try:
        scored = maintenance_predictor().assess_frame(read_csv_limited(data))
    except UploadError as e:
        raise HTTPException(400, str(e)) from e
    except (KeyError, ValueError, pd.errors.ParserError) as e:
        raise HTTPException(400, f"Could not score CSV: {e}") from e
    return {
        "rows": int(len(scored)),
        "alert_counts": scored["alert_level"].value_counts().to_dict(),
        "results": scored.to_dict(orient="records"),
    }


@app.get("/incidents")
def list_incidents(limit: int = Query(100, ge=1, le=5000)) -> list[dict]:
    from safetyai.events import IncidentStore

    df = IncidentStore(INCIDENT_DB).frame().head(limit)
    df["ts_utc"] = df["ts_utc"].astype(str)
    return df.to_dict(orient="records")


@app.get("/incidents/summary")
def incidents_summary() -> dict:
    from safetyai.events import IncidentStore

    return IncidentStore(INCIDENT_DB).summary()


@app.post("/ppe/check")
async def check_ppe(file: UploadFile = File(...), zone: str | None = Query(None)) -> dict:
    data = await read_limited(file, MAX_IMAGE_BYTES)
    try:
        image = decode_image(data)
    except UploadError as e:
        raise HTTPException(400, str(e)) from e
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
