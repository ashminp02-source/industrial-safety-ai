# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""PPE compliance check on single images.

Usage::

    python -m safetyai.vision.detect --source site.jpg --zone construction --save out.jpg

For video files, webcams and CCTV streams use the live monitor (tracking, alert
confirmation, incident database)::

    python -m safetyai.vision.monitor --source rtsp://camera/stream --camera gate-1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from safetyai.config import PPE_WEIGHTS_PATH
from safetyai.vision.compliance import ComplianceReport, Detection, ZonePolicy, evaluate

GREEN, RED, ORANGE, YELLOW = (40, 180, 40), (40, 40, 220), (0, 140, 255), (0, 215, 255)
SHORT = {"missing": "no {}", "unseen": "{}?", "restricted": "IN {}"}


class PPEDetector:
    def __init__(self, weights: Path | str = PPE_WEIGHTS_PATH, policy: ZonePolicy | None = None,
                 imgsz: int = 640, device: str | None = None):
        # Security and privacy: never pip-install packages at runtime and send no usage
        # statistics. Set these variables to "false" yourself to change this.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO  # heavy import kept local

        self.model = YOLO(str(weights))
        self.policy = policy or ZonePolicy.load()
        self.imgsz = imgsz
        self.device = device

    def _to_detections(self, result) -> list[Detection]:
        names, boxes = result.names, result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            Detection(names[int(c)], float(s), tuple(map(float, b)), tid)
            for b, s, c, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(),
                                    boxes.cls.tolist(), ids)
        ]

    def detect(self, image: np.ndarray, track: bool = False) -> list[Detection]:
        kwargs = dict(imgsz=self.imgsz, conf=self.policy.min_confidence, verbose=False,
                      device=self.device)
        if track:
            result = self.model.track(image, persist=True, tracker="bytetrack.yaml",
                                      **kwargs)[0]
        else:
            result = self.model.predict(image, **kwargs)[0]
        return self._to_detections(result)

    def check(self, image: np.ndarray, zone: str | None = None, track: bool = False
              ) -> tuple[ComplianceReport, np.ndarray, list[Detection]]:
        dets = self.detect(image, track=track)
        h, w = image.shape[:2]
        report = evaluate(dets, self.policy, zone, image_size=(w, h))
        return report, annotate(image, report, dets, self.policy), dets


def _short(code: str) -> str:
    if code == "near_forklift":
        return "FORKLIFT"
    kind, _, arg = code.partition(":")
    return SHORT[kind].format(arg)


def annotate(image: np.ndarray, report: ComplianceReport, dets: list[Detection],
             policy: ZonePolicy | None = None) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    if policy:
        for name, poly in policy.restricted_areas.items():
            pts = np.array([[int(x * w), int(y * h)] for x, y in poly], np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], YELLOW)
            out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
            cv2.polylines(out, [pts], True, YELLOW, 2)
            cv2.putText(out, f"RESTRICTED: {name}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, YELLOW, 2)
    for d in dets:
        if d.label == "forklift":
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), ORANGE, 2)
            cv2.putText(out, "forklift", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        ORANGE, 2)
    for p in report.people:
        x1, y1, x2, y2 = map(int, p.box)
        color = GREEN if p.compliant else RED
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        text = f"#{p.person_id} " + ("OK" if p.compliant else ",".join(map(_short, p.issues)))
        cv2.putText(out, text, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    banner = (f"Zone: {report.zone} | people: {len(report.people)} | "
              f"compliance: {report.compliance_rate:.0%}")
    cv2.rectangle(out, (0, 0), (w, 28), (30, 30, 30), -1)
    cv2.putText(out, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="image file")
    p.add_argument("--weights", default=str(PPE_WEIGHTS_PATH))
    p.add_argument("--zone", default=None)
    p.add_argument("--save", type=Path, help="write the annotated image here")
    args = p.parse_args()

    image = cv2.imread(args.source)
    if image is None:
        raise SystemExit(f"Cannot read image {args.source}. For video/camera streams use "
                         "`python -m safetyai.vision.monitor`.")
    report, vis, _ = PPEDetector(args.weights).check(image, args.zone)
    print(json.dumps(report.to_dict(), indent=2))
    if args.save:
        cv2.imwrite(str(args.save), vis)


if __name__ == "__main__":
    main()
