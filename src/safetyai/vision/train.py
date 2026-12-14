# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Fine-tune a YOLO detector on the open Construction-PPE dataset.

The dataset (CC BY 4.0, Ultralytics, ~1,000 annotated site images, 12 classes incl.
helmet / no_helmet, vest / no_vest, gloves, boots, goggles, Person and forklift)
downloads automatically on first use.

Usage::

    python -m safetyai.vision.train --device 0                  # GPU (e.g. free Colab T4)
    python -m safetyai.vision.train --epochs 1 --imgsz 320 --fraction 0.1 --device cpu  # smoke
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from safetyai.config import PPE_WEIGHTS_PATH, REPORTS_DIR, ROOT, ensure_dirs

DATASET_YAML = "construction-ppe.yaml"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default="yolo11s.pt", help="pretrained checkpoint to fine-tune")
    p.add_argument("--data", default=DATASET_YAML)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="'cpu', '0', ... (auto when omitted)")
    p.add_argument("--fraction", type=float, default=1.0, help="fraction of train set to use")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=30,
                   help="early stopping: stop after N epochs without val improvement")
    args = p.parse_args()

    from ultralytics import YOLO

    ensure_dirs()
    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, fraction=args.fraction, seed=args.seed, patience=args.patience,
        project=str(ROOT / "runs"), name="ppe", exist_ok=True, plots=True,
    )
    best = Path(model.trainer.best)
    shutil.copy(best, PPE_WEIGHTS_PATH)

    val = YOLO(str(PPE_WEIGHTS_PATH)).val(data=args.data, imgsz=args.imgsz, device=args.device,
                                          project=str(ROOT / "runs"), name="ppe_val",
                                          exist_ok=True)
    names = val.names
    report = {
        "dataset": args.data,
        "base_model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "train_fraction": args.fraction,
        "mAP50": round(float(val.box.map50), 4),
        "mAP50_95": round(float(val.box.map), 4),
        "precision": round(float(val.box.mp), 4),
        "recall": round(float(val.box.mr), 4),
        "per_class_mAP50_95": {
            names[int(c)]: round(float(val.box.maps[int(c)]), 4)
            for c in val.box.ap_class_index
        },
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (REPORTS_DIR / "ppe_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved weights to {PPE_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
