"""Run PPE compliance checks on images, videos or a webcam.

Usage::

    python -m safetyai.vision.detect --source site.jpg --zone construction --save out.jpg
    python -m safetyai.vision.detect --source cctv.mp4 --events reports/events.csv
    python -m safetyai.vision.detect --source 0          # webcam
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from safetyai.config import PPE_WEIGHTS_PATH
from safetyai.vision.compliance import ComplianceReport, Detection, ZonePolicy, evaluate

GREEN, RED, ORANGE = (40, 180, 40), (40, 40, 220), (0, 140, 255)


class PPEDetector:
    def __init__(self, weights: Path | str = PPE_WEIGHTS_PATH, policy: ZonePolicy | None = None,
                 imgsz: int = 640):
        from ultralytics import YOLO  # heavy import kept local

        self.model = YOLO(str(weights))
        self.policy = policy or ZonePolicy.load()
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[Detection]:
        result = self.model.predict(image, imgsz=self.imgsz, conf=self.policy.min_confidence,
                                    verbose=False)[0]
        names = result.names
        return [
            Detection(names[int(c)], float(s), tuple(map(float, b)))
            for b, s, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                               result.boxes.cls.tolist())
        ]

    def check(self, image: np.ndarray, zone: str | None = None
              ) -> tuple[ComplianceReport, np.ndarray, list[Detection]]:
        dets = self.detect(image)
        report = evaluate(dets, self.policy, zone)
        return report, annotate(image, report, dets), dets


def annotate(image: np.ndarray, report: ComplianceReport, dets: list[Detection]) -> np.ndarray:
    out = image.copy()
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
        issues = [f"no {i}" for i in p.missing] + [f"{i}?" for i in p.not_detected]
        if p.near_forklift:
            issues.append("FORKLIFT")
        text = f"#{p.person_id} OK" if p.compliant else f"#{p.person_id} " + ",".join(issues)
        cv2.putText(out, text, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    banner = f"Zone: {report.zone} | people: {len(report.people)} | " \
             f"compliance: {report.compliance_rate:.0%}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (30, 30, 30), -1)
    cv2.putText(out, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def run_stream(detector: PPEDetector, source: str, zone: str | None, events_csv: Path | None,
               save: Path | None, show: bool, cooldown_s: float = 5.0) -> None:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    writer, last_logged = None, {}
    log = None
    if events_csv:
        events_csv.parent.mkdir(parents=True, exist_ok=True)
        new = not events_csv.exists()
        log_file = events_csv.open("a", newline="")
        log = csv.writer(log_file)
        if new:
            log.writerow(["timestamp_utc", "source", "frame", "zone", "violation"])
    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        report, vis, _ = detector.check(frame, zone)
        now = time.monotonic()
        for v in report.violations:
            # Person ids are per-frame, so de-duplicate on the violation type.
            key = v.split(": ", 1)[1]
            if log and now - last_logged.get(key, -1e9) >= cooldown_s:
                log.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), source,
                              frame_no, report.zone, v])
                last_logged[key] = now
        if save:
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if show:
            cv2.imshow("SafetyAI PPE monitor (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    if log:
        log_file.close()
    cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="image, video file, stream URL or webcam index")
    p.add_argument("--weights", default=str(PPE_WEIGHTS_PATH))
    p.add_argument("--zone", default=None)
    p.add_argument("--save", type=Path, help="write annotated image/video here")
    p.add_argument("--events", type=Path, help="append violation events to this CSV")
    p.add_argument("--show", action="store_true", help="display a live window")
    args = p.parse_args()

    detector = PPEDetector(args.weights)
    if Path(args.source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        image = cv2.imread(args.source)
        if image is None:
            raise SystemExit(f"Cannot read image {args.source}")
        report, vis, _ = detector.check(image, args.zone)
        print(report.to_dict())
        if args.save:
            cv2.imwrite(str(args.save), vis)
    else:
        run_stream(detector, args.source, args.zone, args.events, args.save, args.show)


if __name__ == "__main__":
    main()
