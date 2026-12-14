# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Data loading for the AI4I 2020 Predictive Maintenance dataset.

Real data
---------
Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning
Repository. https://doi.org/10.24432/C5HS5C  (license: CC BY 4.0)

Simulator
---------
``simulate_ai4i`` re-implements the generation rules published with the dataset so the
pipeline, tests, CI and the dashboard's live stream can run without a download. It is
**not** the real dataset: always report metrics from ``source="uci"``.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from safetyai.config import DATA_DIR

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
CSV_NAME = "ai4i2020.csv"

COLUMNS = [
    "UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF",
]
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_MODE_NAMES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
    "RNF": "Random failure",
}
# Overstrain limits (tool wear x torque, min*Nm) per product quality variant.
OSF_LIMITS = {"L": 11_000, "M": 12_000, "H": 13_000}


def download_ai4i(dest_dir: Path = DATA_DIR, url: str = UCI_URL) -> Path:
    """Download the official dataset from UCI and return the CSV path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / CSV_NAME
    if out.exists():
        return out
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        out.write_bytes(zf.read(name))
    validate(pd.read_csv(out), expect_official=True)
    return out


def validate(df: pd.DataFrame, expect_official: bool = False) -> None:
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if expect_official and len(df) != 10_000:
        raise ValueError(f"Official AI4I 2020 has 10,000 rows, got {len(df)}")


def simulate_ai4i(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic data with the published AI4I 2020 generation rules."""
    rng = np.random.default_rng(seed)

    types = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])

    def ar1(mean: float, std: float, phi: float = 0.99) -> np.ndarray:
        x = np.empty(n)
        x[0] = mean + rng.normal(0, std)
        eps = rng.normal(0, std * np.sqrt(1 - phi**2), n)
        for t in range(1, n):
            x[t] = mean + phi * (x[t - 1] - mean) + eps[t]
        return x

    air = ar1(300.0, 2.0)
    process = air + 10.0 + ar1(0.0, 1.0)
    torque = np.clip(rng.normal(40.0, 10.0, n), 3.8, None)
    rpm = np.clip(1538 - 15.0 * (torque - 40.0) + rng.normal(0, 80, n), 1168, None).round()

    # Tool wear grows by 5/3/2 min for H/M/L; tool is replaced (sometimes after failing)
    # once wear reaches a random limit between 200 and 240 min.
    wear_inc = {"H": 5, "M": 3, "L": 2}
    wear = np.zeros(n, dtype=int)
    twf = np.zeros(n, dtype=int)
    current, limit = 0, rng.integers(200, 241)
    for i, t in enumerate(types):
        current += wear_inc[t]
        wear[i] = current
        if current >= limit:
            twf[i] = int(rng.random() < 0.36)
            current, limit = 0, rng.integers(200, 241)

    power = torque * rpm * 2 * np.pi / 60
    hdf = ((process - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = wear * torque > np.vectorize(OSF_LIMITS.get)(types)
    rnf = rng.random(n) < 0.001

    df = pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": [f"{t}{i:05d}" for i, t in enumerate(types, start=1)],
        "Type": types,
        "Air temperature [K]": air.round(1),
        "Process temperature [K]": process.round(1),
        "Rotational speed [rpm]": rpm.astype(int),
        "Torque [Nm]": torque.round(1),
        "Tool wear [min]": wear,
        "TWF": twf,
        "HDF": hdf.astype(int),
        "PWF": pwf.astype(int),
        "OSF": osf.astype(int),
        "RNF": rnf.astype(int),
    })
    df["Machine failure"] = df[FAILURE_MODES].max(axis=1)
    return df[COLUMNS]


def load_dataset(source: str = "uci", path: Path | None = None, seed: int = 42) -> pd.DataFrame:
    """Load data. ``source`` is ``"uci"`` (official, downloaded), ``"csv"`` or ``"simulated"``."""
    if source == "simulated":
        return simulate_ai4i(seed=seed)
    if source == "csv":
        if path is None:
            raise ValueError("source='csv' needs a path")
        df = pd.read_csv(path)
    elif source == "uci":
        df = pd.read_csv(download_ai4i())
    else:
        raise ValueError(f"Unknown source {source!r}")
    validate(df)
    return df
