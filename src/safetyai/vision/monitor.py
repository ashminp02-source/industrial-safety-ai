# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Live safety monitor for CCTV streams, video files and webcams.

- ByteTrack follows each worker, so alerts are per person, not per frame.
- A violation becomes an incident only after it is seen in ``confirm_frames`` of the last
  ``window`` processed frames (removes one-frame detector flicker), and the same
  person/violation is not re-alerted within ``cooldown_s``.
- Each incident is stored in SQLite with an evidence snapshot and optionally pushed to a
  Slack / Teams / custom webhook.
- RTSP/HTTP streams reconnect automatically when the camera drops.

Usage::

    python -m safetyai.vision.monitor --source rtsp://user:pass@10.0.0.5/stream1 \\
        --camera gate-1 --zone construction --webhook https://hooks.slack.com/...
    python -m safetyai.vision.monitor --source shift.mp4 --camera dock-2 --save out.mp4
    python -m safetyai.vision.monitor --source 0 --show            # webcam
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from safetyai.config import PPE_WEIGHTS_PATH, REPORTS_DIR
from safetyai.events import DEFAULT_DB, Incident, IncidentStore, send_webhook
from safetyai.vision.compliance import ComplianceReport, describe_issue

log = logging.getLogger("safetyai.monitor")


class ViolationDebouncer:
    """Turns noisy per-frame violations into confirmed, de-duplicated alerts."""

    def __init__(self, confirm_frames: int = 6, window: int = 10, cooldown_s: float = 60.0):
        if not 1 <= confirm_frames <= window:
            raise ValueError("need 1 <= confirm_frames <= window")
        self.confirm_frames, self.window, self.cooldown_s = confirm_frames, window, cooldown_s
        self._history: dict[tuple[int, str], deque[bool]] = {}
        self._last_alert: dict[tuple[int, str], float] = {}

    def update(self, issues: dict[int, list[str]], now: float) -> list[tuple[int, str]]:
        """``issues`` maps person id -> violation codes seen in this frame.
        Returns the (person id, code) pairs that should raise an alert now."""
        seen = {(pid, code) for pid, codes in issues.items() for code in codes}
        for key in seen - self._history.keys():
            self._history[key] = deque(maxlen=self.window)
        confirmed = []
        for key in list(self._history):
            hist = self._history[key]
            hist.append(key in seen)
            if not any(hist):  # gone for a whole window: forget it
                del self._history[key]
                continue
            if (sum(hist) >= self.confirm_frames
                    and now - self._last_alert.get(key, float("-inf")) >= self.cooldown_s):
                self._last_alert[key] = now
                confirmed.append(key)
        return confirmed


@dataclass
class MonitorConfig:
    camera: str = "camera-1"
    zone: str | None = None
    confirm_frames: int = 6
    window: int = 10
    cooldown_s: float = 60.0
    stride: int = 1                   # process every Nth frame to save compute
    webhook_url: str | None = None
    snapshot_dir: Path = REPORTS_DIR / "snapshots"
    db_path: Path = DEFAULT_DB


class SafetyMonitor:
    def __init__(self, detector, cfg: MonitorConfig, store: IncidentStore | None = None):
        self.detector, self.cfg = detector, cfg
        self.store = store or IncidentStore(cfg.db_path)
        self.debouncer = ViolationDebouncer(cfg.confirm_frames, cfg.window, cfg.cooldown_s)
        cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def handle(self, report: ComplianceReport, vis, now: float) -> list[Incident]:
        """Confirm violations for one processed frame and record the resulting incidents."""
        import cv2

        issues = {p.person_id: p.issues for p in report.people}
        incidents = []
        for pid, code in self.debouncer.update(issues, now):
            inc = Incident(self.cfg.camera, report.zone, pid, code, describe_issue(code))
            stamp = inc.ts_utc.replace(":", "").replace("-", "")
            name = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{self.cfg.camera}_{stamp}_p{pid}_{code}")
            snap = self.cfg.snapshot_dir / f"{name}.jpg"
            cv2.imwrite(str(snap), vis)
            inc.snapshot = str(snap)
            self.store.add(inc)
            if self.cfg.webhook_url:
                send_webhook(self.cfg.webhook_url, inc)
            log.warning("INCIDENT %s person %s: %s", self.cfg.camera, pid, inc.description)
            incidents.append(inc)
        return incidents

    def run(self, source: str, save: Path | None = None, show: bool = False,
            max_frames: int | None = None, reconnect_attempts: int = 10,
            progress: Callable[[int, int], None] | None = None) -> dict:
        """Process ``source``. ``progress(frames_read, total_frames)`` is called after each
        processed frame (total is 0 for live streams)."""
        import cv2

        is_stream = source.isdigit() or "://" in source
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        total = 0 if is_stream else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        writer, frame_no, processed, n_incidents, failures = None, 0, 0, 0, 0
        t0 = time.monotonic()
        try:
            while max_frames is None or frame_no < max_frames:
                ok, frame = cap.read()
                if not ok:
                    if is_stream and failures < reconnect_attempts:
                        failures += 1
                        log.warning("Stream lost, reconnecting (%d/%d)", failures,
                                    reconnect_attempts)
                        cap.release()
                        time.sleep(min(2 ** failures, 30))
                        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
                        continue
                    break
                failures = 0
                frame_no += 1
                if (frame_no - 1) % self.cfg.stride:
                    continue
                processed += 1
                report, vis, _ = self.detector.check(frame, self.cfg.zone, track=True)
                n_incidents += len(self.handle(report, vis, time.monotonic()))
                if progress:
                    progress(frame_no, total)
                if save:
                    if writer is None:
                        fps = (cap.get(cv2.CAP_PROP_FPS) or 25) / self.cfg.stride
                        writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if show:
                    cv2.imshow(f"SafetyAI - {self.cfg.camera} (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        elapsed = time.monotonic() - t0
        return {"frames_read": frame_no, "frames_processed": processed,
                "incidents": n_incidents,
                "processing_fps": round(processed / elapsed, 2) if elapsed else 0.0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="RTSP/HTTP URL, video file or webcam index")
    p.add_argument("--camera", default="camera-1", help="camera name stored with incidents")
    p.add_argument("--zone", default=None, help="zone policy name (configs/zone_policy.yaml)")
    p.add_argument("--weights", default=str(PPE_WEIGHTS_PATH))
    p.add_argument("--device", default=None, help="'cpu', '0' (GPU), ...")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--confirm-frames", type=int, default=6)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--cooldown", type=float, default=60.0, help="seconds between repeat alerts")
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    p.add_argument("--webhook", default=os.environ.get("SAFETYAI_WEBHOOK_URL"),
                   help="Slack/Teams/custom webhook (or env SAFETYAI_WEBHOOK_URL)")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--save", type=Path, help="write annotated video here")
    p.add_argument("--show", action="store_true", help="display a live window")
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from safetyai.vision.detect import PPEDetector

    detector = PPEDetector(args.weights, imgsz=args.imgsz, device=args.device)
    cfg = MonitorConfig(camera=args.camera, zone=args.zone, confirm_frames=args.confirm_frames,
                        window=args.window, cooldown_s=args.cooldown, stride=args.stride,
                        webhook_url=args.webhook, db_path=args.db)
    stats = SafetyMonitor(detector, cfg).run(args.source, args.save, args.show, args.max_frames)
    log.info("Done: %s", stats)


if __name__ == "__main__":
    main()
