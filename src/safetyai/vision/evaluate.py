# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""System-level evaluation: does the full pipeline (detector + compliance rules) make the
right helmet decision for each worker?

mAP scores the detector box by box. A safety officer cares about something else: for each
worker, was the alert decision right? This script matches every labelled worker in the
validation set to the pipeline's output and scores the helmet decision.

Ground truth per worker: "helmet" if a labelled helmet box lies on them, "no helmet" if a
labelled no_helmet box does; workers with neither label are skipped.

Usage::

    python -m safetyai.vision.evaluate --weights models/ppe_yolo.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from safetyai.config import PPE_WEIGHTS_PATH, REPORTS_DIR
from safetyai.vision.compliance import _overlap_fraction

NAMES = {0: "helmet", 5: "person", 6: "no_helmet"}  # Construction-PPE class ids used here


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def ground_truth(label_file: Path, w: int, h: int) -> list[tuple[tuple, bool]]:
    """Return [(person_box, wears_helmet)] for workers with a helmet/no_helmet label."""
    boxes = {"person": [], "helmet": [], "no_helmet": []}
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or int(parts[0]) not in NAMES:
            continue
        c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:5])
        boxes[NAMES[c]].append(((xc - bw / 2) * w, (yc - bh / 2) * h,
                                (xc + bw / 2) * w, (yc + bh / 2) * h))
    out = []
    for p in boxes["person"]:
        has = any(_overlap_fraction(b, p) >= 0.5 for b in boxes["helmet"])
        lacks = any(_overlap_fraction(b, p) >= 0.5 for b in boxes["no_helmet"])
        if has != lacks:  # exactly one label: unambiguous
            out.append((p, has))
    return out


def evaluate_dataset(detector, images_dir: Path, labels_dir: Path, zone: str = "construction"
                     ) -> dict:
    tp = fn = fp = tn = missed_people = 0
    for img_path in sorted(images_dir.glob("*.jpg")):
        label = labels_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None or not label.exists():
            continue
        h, w = img.shape[:2]
        gt = ground_truth(label, w, h)
        if not gt:
            continue
        report, _, _ = detector.check(img, zone)
        for gt_box, wears in gt:
            match = max(report.people, key=lambda p: iou(p.box, gt_box), default=None)
            if match is None or iou(match.box, gt_box) < 0.5:
                missed_people += 1
                # An undetected worker gets no alert.
                fn += not wears
                tn += wears
                continue
            alert = "helmet" in match.missing or "helmet" in match.not_detected
            if not wears:
                tp += alert
                fn += not alert
            else:
                fp += alert
                tn += not alert
    total = tp + fn + fp + tn
    return {
        "workers_evaluated": total,
        "workers_without_helmet": tp + fn,
        "decision_accuracy": round((tp + tn) / total, 4) if total else None,
        "no_helmet_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "alert_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "false_alarm_rate": round(fp / (fp + tn), 4) if fp + tn else None,
        "workers_not_detected": missed_people,
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--weights", default=str(PPE_WEIGHTS_PATH))
    p.add_argument("--data-root", type=Path, default=Path("datasets/construction-ppe"),
                   help="folder holding images/val and labels/val")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    from safetyai.vision.detect import PPEDetector

    result = evaluate_dataset(PPEDetector(args.weights, device=args.device),
                              args.data_root / "images" / "val", args.data_root / "labels" / "val")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "ppe_system_eval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
