# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Project-wide paths. Override the root with the SAFETYAI_HOME environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SAFETYAI_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CONFIGS_DIR = ROOT / "configs"

MAINTENANCE_MODEL_PATH = MODELS_DIR / "maintenance.joblib"
PPE_WEIGHTS_PATH = MODELS_DIR / "ppe_yolo.pt"


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
