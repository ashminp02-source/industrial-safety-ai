# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Safety incident storage (SQLite) and alert notifications (webhooks).

SQLite needs no server and is enough for one site; the schema is plain SQL, so moving to
PostgreSQL for a multi-site deployment is a connection-string change.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from safetyai.config import REPORTS_DIR

log = logging.getLogger(__name__)
DEFAULT_DB = REPORTS_DIR / "incidents.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc      TEXT    NOT NULL,
    camera      TEXT    NOT NULL,
    zone        TEXT    NOT NULL,
    person_id   INTEGER,
    issue       TEXT    NOT NULL,
    description TEXT    NOT NULL,
    snapshot    TEXT
);
CREATE INDEX IF NOT EXISTS idx_incidents_ts ON incidents (ts_utc);
"""


@dataclass
class Incident:
    camera: str
    zone: str
    person_id: int | None
    issue: str
    description: str
    snapshot: str | None = None
    ts_utc: str = ""

    def __post_init__(self) -> None:
        if not self.ts_utc:
            self.ts_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")


class IncidentStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, inc: Incident) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO incidents (ts_utc, camera, zone, person_id, issue, description,"
                " snapshot) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (inc.ts_utc, inc.camera, inc.zone, inc.person_id, inc.issue, inc.description,
                 inc.snapshot),
            )
            return int(cur.lastrowid)

    def frame(self, since: str | None = None) -> pd.DataFrame:
        query, args = "SELECT * FROM incidents", ()
        if since:
            query, args = query + " WHERE ts_utc >= ?", (since,)
        with self._connect() as con:
            df = pd.read_sql_query(query + " ORDER BY ts_utc DESC", con, params=args)
        df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
        return df

    def summary(self) -> dict:
        df = self.frame()
        if df.empty:
            return {"total": 0, "by_issue": {}, "by_camera": {}, "by_day": {}}
        return {
            "total": int(len(df)),
            "by_issue": df["issue"].value_counts().to_dict(),
            "by_camera": df["camera"].value_counts().to_dict(),
            "by_day": {str(k): int(v) for k, v in
                       df.groupby(df["ts_utc"].dt.date).size().items()},
        }


def send_webhook(url: str, inc: Incident, blocking: bool = False) -> None:
    """POST an alert. The ``text`` field is understood by Slack and Microsoft Teams incoming
    webhooks; the full incident is attached for other receivers. Sent in a background thread
    so a slow network never stalls the video loop."""
    payload = {
        "text": f":rotating_light: [{inc.camera} / {inc.zone}] Person {inc.person_id}: "
                f"{inc.description} at {inc.ts_utc}",
        "incident": asdict(inc),
    }

    def _send() -> None:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5).close()  # noqa: S310 (operator-configured URL)
        except Exception as e:  # alerts must never crash monitoring
            log.warning("Webhook failed: %s", e)

    if blocking:
        _send()
    else:
        threading.Thread(target=_send, daemon=True).start()
