# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Feature engineering grounded in the physics of the machining process."""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_RENAME = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Type": "type",
}
TYPE_CODE = {"L": 0, "M": 1, "H": 2}

FEATURES = [
    "type_code",
    "air_temp_k",
    "process_temp_k",
    "rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",   # heat dissipation driver
    "power_w",       # mechanical power = torque * angular speed
    "strain_minnm",  # tool wear * torque (overstrain driver)
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Accept raw AI4I columns or already-snake_case columns; return model features.

    Identifiers (UDI, Product ID) and failure-mode flags are deliberately excluded to
    avoid target leakage.
    """
    x = df.rename(columns=RAW_RENAME).copy()
    if "type_code" not in x:
        x["type_code"] = x["type"].map(TYPE_CODE)
    if x["type_code"].isna().any():
        raise ValueError("Product type must be one of L, M, H")
    x["temp_diff_k"] = x["process_temp_k"] - x["air_temp_k"]
    x["power_w"] = x["torque_nm"] * x["rpm"] * 2 * np.pi / 60
    x["strain_minnm"] = x["tool_wear_min"] * x["torque_nm"]
    return x[FEATURES].astype(float)
