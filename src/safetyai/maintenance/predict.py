"""Inference: turn a sensor reading into a risk score, alert level and explanation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from safetyai.config import MAINTENANCE_MODEL_PATH
from safetyai.maintenance.data import FAILURE_MODE_NAMES, OSF_LIMITS
from safetyai.maintenance.features import build_features


@dataclass
class SensorReading:
    type: str  # product quality variant: L, M or H
    air_temp_k: float
    process_temp_k: float
    rpm: float
    torque_nm: float
    tool_wear_min: float


@dataclass
class RiskAssessment:
    failure_probability: float
    alert_level: str  # OK | WARNING | CRITICAL
    likely_failure_modes: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def rule_based_reasons(r: SensorReading) -> list[str]:
    """Human-readable, physics-based explanations an operator can act on."""
    reasons = []
    diff = r.process_temp_k - r.air_temp_k
    power = r.torque_nm * r.rpm * 2 * 3.141592653589793 / 60
    strain = r.tool_wear_min * r.torque_nm
    limit = OSF_LIMITS.get(r.type, 11_000)
    if diff < 8.6 and r.rpm < 1380:
        reasons.append(f"Poor heat dissipation: temp difference {diff:.1f} K with {r.rpm:.0f} rpm")
    if power < 3500 or power > 9000:
        reasons.append(f"Power {power:.0f} W outside safe band 3500-9000 W")
    if strain > 0.9 * limit:
        reasons.append(f"Tool strain {strain:.0f} min*Nm near/over limit {limit} for type {r.type}")
    if r.tool_wear_min >= 200:
        reasons.append(f"Tool wear {r.tool_wear_min:.0f} min: schedule tool replacement")
    return reasons


class MaintenancePredictor:
    def __init__(self, model_path: Path = MAINTENANCE_MODEL_PATH):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.mode_model = bundle["mode_model"]
        self.threshold = bundle["threshold"]
        self.modes = bundle["modes"]
        self.report = bundle["report"]

    def predict_frame(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict_proba(build_features(df))[:, 1], index=df.index)

    def assess(self, reading: SensorReading) -> RiskAssessment:
        x = build_features(pd.DataFrame([asdict(reading)]))
        proba = float(self.model.predict_proba(x)[0, 1])
        if proba >= max(0.5, self.threshold):
            level = "CRITICAL"
        elif proba >= self.threshold:
            level = "WARNING"
        else:
            level = "OK"
        mode_probs = [est.predict_proba(x)[0, 1] for est in self.mode_model.estimators_]
        likely = [FAILURE_MODE_NAMES[m] for m, p in zip(self.modes, mode_probs) if p >= 0.5]
        return RiskAssessment(round(proba, 4), level, likely, rule_based_reasons(reading))
