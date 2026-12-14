# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from safetyai.events import Incident, IncidentStore, send_webhook
from safetyai.vision.compliance import Detection, ZonePolicy, evaluate, point_in_polygon
from safetyai.vision.monitor import MonitorConfig, SafetyMonitor, ViolationDebouncer

# ---------- alert confirmation ----------

def test_single_frame_flicker_does_not_alert():
    d = ViolationDebouncer(confirm_frames=3, window=5, cooldown_s=60)
    assert d.update({1: ["missing:helmet"]}, now=0) == []
    for t in range(1, 6):
        assert d.update({1: []}, now=t) == []


def test_persistent_violation_alerts_once_then_cooldown():
    d = ViolationDebouncer(confirm_frames=3, window=5, cooldown_s=60)
    fired = [d.update({1: ["missing:helmet"]}, now=t) for t in range(10)]
    assert fired[2] == [(1, "missing:helmet")]           # confirmed on 3rd frame
    assert sum(len(f) for f in fired) == 1                # not repeated within cooldown
    assert d.update({1: ["missing:helmet"]}, now=100) == [(1, "missing:helmet")]


def test_alerts_are_per_person_and_per_violation():
    d = ViolationDebouncer(confirm_frames=2, window=3, cooldown_s=60)
    d.update({1: ["missing:helmet"], 2: ["near_forklift"]}, now=0)
    fired = d.update({1: ["missing:helmet"], 2: ["near_forklift"]}, now=1)
    assert sorted(fired) == [(1, "missing:helmet"), (2, "near_forklift")]


def test_intermittent_detection_still_confirms():
    d = ViolationDebouncer(confirm_frames=3, window=5, cooldown_s=60)
    pattern = [True, False, True, False, True]  # detector misses every other frame
    fired = [d.update({7: ["missing:vest"] if on else []}, now=t)
             for t, on in enumerate(pattern)]
    assert fired[-1] == [(7, "missing:vest")]


def test_invalid_debouncer_config():
    with pytest.raises(ValueError):
        ViolationDebouncer(confirm_frames=5, window=3)


# ---------- restricted areas ----------

SQUARE = [(0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0)]


def test_point_in_polygon():
    assert point_in_polygon(0.75, 0.75, SQUARE)
    assert not point_in_polygon(0.25, 0.75, SQUARE)


def test_person_in_restricted_area_uses_feet_position():
    policy = ZonePolicy(zones={"z": []}, default_zone="z", restricted_areas={"press": SQUARE})
    inside = Detection("Person", 0.9, (700, 500, 800, 900))   # feet at (750, 900)
    outside = Detection("Person", 0.9, (100, 500, 200, 900))
    r = evaluate([inside, outside], policy, image_size=(1000, 1000))
    by_x = sorted(r.people, key=lambda p: p.box[0])
    assert by_x[0].restricted_areas == []
    assert by_x[1].restricted_areas == ["press"] and "restricted:press" in by_x[1].issues


def test_track_id_becomes_person_id():
    policy = ZonePolicy(zones={"z": []}, default_zone="z")
    r = evaluate([Detection("Person", 0.9, (0, 0, 10, 30), track_id=42)], policy)
    assert r.people[0].person_id == 42


def test_unseen_ppe_can_be_disabled():
    policy = ZonePolicy(zones={"z": ["helmet"]}, default_zone="z", strict_ppe=[])
    r = evaluate([Detection("Person", 0.9, (0, 0, 100, 300))], policy)
    assert r.people[0].compliant


# ---------- incident store, webhook, monitor ----------

def test_incident_store_roundtrip(tmp_path):
    store = IncidentStore(tmp_path / "db.sqlite")
    store.add(Incident("gate-1", "construction", 3, "missing:helmet", "missing helmet"))
    store.add(Incident("gate-1", "construction", 4, "near_forklift", "too close to forklift"))
    df = store.frame()
    assert len(df) == 2 and set(df["issue"]) == {"missing:helmet", "near_forklift"}
    s = store.summary()
    assert s["total"] == 2 and s["by_camera"] == {"gate-1": 2}


def test_webhook_posts_json():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    inc = Incident("dock", "warehouse", 1, "missing:vest", "missing vest")
    send_webhook(f"http://127.0.0.1:{server.server_port}/hook", inc, blocking=True)
    server.server_close()
    assert received and "missing vest" in received[0]["text"]
    assert received[0]["incident"]["camera"] == "dock"


def test_webhook_failure_does_not_raise():
    inc = Incident("dock", "warehouse", 1, "missing:vest", "missing vest")
    send_webhook("http://127.0.0.1:9/unreachable", inc, blocking=True)


def test_monitor_records_confirmed_incident_with_snapshot(tmp_path):
    pytest.importorskip("cv2")
    policy = ZonePolicy(zones={"z": ["helmet"]}, default_zone="z")
    cfg = MonitorConfig(camera="cam/1", confirm_frames=2, window=3,
                        snapshot_dir=tmp_path / "snaps", db_path=tmp_path / "db.sqlite")
    mon = SafetyMonitor(detector=None, cfg=cfg)
    frame = np.zeros((100, 100, 3), np.uint8)
    dets = [Detection("Person", 0.9, (10, 10, 40, 90), track_id=5),
            Detection("no_helmet", 0.9, (15, 10, 35, 25))]
    report = evaluate(dets, policy)
    assert mon.handle(report, frame, now=0) == []
    [inc] = mon.handle(report, frame, now=1)
    assert inc.person_id == 5 and inc.issue == "missing:helmet"
    assert (tmp_path / "snaps").exists() and len(list((tmp_path / "snaps").iterdir())) == 1
    assert len(mon.store.frame()) == 1
