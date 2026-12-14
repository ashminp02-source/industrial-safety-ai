# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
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
        reasons.append(f"Poor heat dissipation: machine only {diff:.1f} °C warmer than air "
                       f"at {r.rpm:.0f} rpm")
    if power < 3500 or power > 9000:
        reasons.append(f"Power {power:.0f} W outside safe range 3500-9000 W")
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

    def _level(self, proba: float) -> str:
        if proba >= max(0.5, self.threshold):
            return "CRITICAL"
        return "WARNING" if proba >= self.threshold else "OK"

    def assess_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score many readings at once (raw AI4I or snake_case columns). Returns ``df`` with
        failure_probability, alert_level, likely_failure_modes and reasons columns added."""
        x = build_features(df)
        proba = self.model.predict_proba(x)[:, 1]
        mode_probs = [est.predict_proba(x)[:, 1] for est in self.mode_model.estimators_]
        out = df.copy()
        out["failure_probability"] = proba.round(4)
        out["alert_level"] = [self._level(p) for p in proba]
        out["likely_failure_modes"] = [
            "; ".join(FAILURE_MODE_NAMES[m] for m, mp in zip(self.modes, row) if mp >= 0.5)
            for row in zip(*mode_probs)
        ]
        types = df["type"] if "type" in df else df["Type"]
        out["reasons"] = [
            "; ".join(rule_based_reasons(SensorReading(t, *vals)))
            for t, vals in zip(types, x[["air_temp_k", "process_temp_k", "rpm", "torque_nm",
                                         "tool_wear_min"]].itertuples(index=False))
        ]
        return out

    def assess(self, reading: SensorReading) -> RiskAssessment:
        x = build_features(pd.DataFrame([asdict(reading)]))
        proba = float(self.model.predict_proba(x)[0, 1])
        level = self._level(proba)
        mode_probs = [est.predict_proba(x)[0, 1] for est in self.mode_model.estimators_]
        likely = [FAILURE_MODE_NAMES[m] for m, p in zip(self.modes, mode_probs) if p >= 0.5]
        return RiskAssessment(round(proba, 4), level, likely, rule_based_reasons(reading))
