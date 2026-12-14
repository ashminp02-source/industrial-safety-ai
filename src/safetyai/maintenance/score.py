# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Batch-score a CSV of machine readings (e.g. a shift export from the plant historian/SCADA).

Accepted columns: the AI4I names (``Type``, ``Air temperature [K]``, ...) or
``type, air_temp_k, process_temp_k, rpm, torque_nm, tool_wear_min``.

Usage::

    python -m safetyai.maintenance.score --input shift.csv --output shift_scored.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from safetyai.config import MAINTENANCE_MODEL_PATH
from safetyai.maintenance.predict import MaintenancePredictor


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=MAINTENANCE_MODEL_PATH)
    args = p.parse_args()

    scored = MaintenancePredictor(args.model).assess_frame(pd.read_csv(args.input))
    scored.to_csv(args.output, index=False)
    counts = scored["alert_level"].value_counts().to_dict()
    print(f"Scored {len(scored)} readings -> {args.output}: {counts}")
    top = scored.sort_values("failure_probability", ascending=False).head(5)
    print(top[["failure_probability", "alert_level", "likely_failure_modes", "reasons"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
