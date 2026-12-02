"""Trace store (API_design_decisions_A1, D19, D21, D22, D26): one SQLite file plus the input images, kept apart from the training data"""
import json
import shutil
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

DECISIONS = ("confirmed", "confirmed_not_accessible", "false_alarm")
REPORT_TYPES = ("lamp_not_detected", "wrong_class", "wrong_pose", "other")

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests(
  request_id TEXT PRIMARY KEY, ts TEXT NOT NULL, station_id TEXT NOT NULL, mode TEXT NOT NULL,
  model_name TEXT, model_version TEXT, model_size TEXT, hazard_present INTEGER NOT NULL, response_json TEXT NOT NULL,
  image_path TEXT, depth_path TEXT, images_deleted INTEGER NOT NULL DEFAULT 0, retained INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS hazard_decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL REFERENCES requests(request_id), ts TEXT NOT NULL,
  station_id TEXT NOT NULL, decision TEXT NOT NULL, note TEXT);
CREATE TABLE IF NOT EXISTS reports(
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL REFERENCES requests(request_id), ts TEXT NOT NULL,
  station_id TEXT NOT NULL, type TEXT NOT NULL, note TEXT, notify INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'open');
CREATE TABLE IF NOT EXISTS display_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, station_id TEXT NOT NULL, display_id TEXT);
CREATE TRIGGER IF NOT EXISTS display_events_no_update BEFORE UPDATE ON display_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS display_events_no_delete BEFORE DELETE ON display_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS decisions_no_update BEFORE UPDATE ON hazard_decisions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS decisions_no_delete BEFORE DELETE ON hazard_decisions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS requests_no_delete BEFORE DELETE ON requests BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS requests_no_rewrite BEFORE UPDATE OF request_id, ts, station_id, mode, model_name, model_version, model_size, hazard_present, response_json
  ON requests BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS reports_no_delete BEFORE DELETE ON reports BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS reports_no_rewrite BEFORE UPDATE OF request_id, ts, station_id, type, note, notify ON reports BEGIN SELECT RAISE(ABORT, 'append-only'); END;
"""


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ext(raw, default=".bin"):
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:3] == b"ply":
        return ".ply"
    return default


class TraceStore:
    def __init__(self, data_dir, retention_days):
        self.dir = Path(data_dir)
        self.images = self.dir / "trace" / "images"
        self.review = self.dir / "review"
        self.images.mkdir(parents=True, exist_ok=True); self.review.mkdir(parents=True, exist_ok=True)
        self.db = self.dir / "trace.db"
        self.retention = timedelta(days=retention_days)
        self.lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        c = sqlite3.connect(self.db, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    def record_request(self, resp, image_bytes, depth_bytes=None):
        """resp: the full response that was sent. Raises on any failure: no record, no answer (the arm must not act, D7)."""
        rid = resp["request_id"]
        with self.lock:
            img = self.images / f"{rid}{_ext(image_bytes, '.img')}"
            img.write_bytes(image_bytes)
            dep = None
            if depth_bytes:
                dep = self.images / f"{rid}_depth{_ext(depth_bytes, '.bin')}"
                dep.write_bytes(depth_bytes)
            with self._conn() as c:
                c.execute("INSERT INTO requests(request_id, ts, station_id, mode, model_name, model_version, model_size, hazard_present, response_json, image_path, depth_path)"
                          " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          (rid, resp["timestamp"], resp["station_id"], resp["mode"], resp["model"]["name"], resp["model"]["version"], resp["model"]["size"],
                           int(resp["hazard"]["present"]), json.dumps(resp), str(img.relative_to(self.dir)), str(dep.relative_to(self.dir)) if dep else None))

    def get_request(self, rid):
        with self._conn() as c:
            return c.execute("SELECT * FROM requests WHERE request_id = ?", (rid,)).fetchone()

    def last_decision(self, rid):
        """The operator's latest hazard answer for this request (confirmed | confirmed_not_accessible | false_alarm) or None."""
        with self._conn() as c:
            r = c.execute("SELECT decision FROM hazard_decisions WHERE request_id = ? ORDER BY id DESC LIMIT 1", (rid,)).fetchone()
        return r["decision"] if r else None

    def _retain(self, c, row):
        """Copy the images and the response of this request to data/review/<request_id>/ (kept until the engineer reviews it)."""
        d = self.review / row["request_id"]
        d.mkdir(parents=True, exist_ok=True)
        for k in ("image_path", "depth_path"):
            if row[k] and (self.dir / row[k]).exists():
                shutil.copy2(self.dir / row[k], d / Path(row[k]).name)
        (d / "response.json").write_text(row["response_json"])
        c.execute("UPDATE requests SET retained = 1 WHERE request_id = ?", (row["request_id"],))

    def record_decision(self, rid, station_id, decision, note=None):
        with self.lock, self._conn() as c:
            row = c.execute("SELECT * FROM requests WHERE request_id = ?", (rid,)).fetchone()
            cur = c.execute("INSERT INTO hazard_decisions(request_id, ts, station_id, decision, note) VALUES(?,?,?,?,?)", (rid, _now(), station_id, decision, note))
            self._retain(c, row)   # confirmed lamps and false alarms are real examples for the training data (D6, D9)
            return cur.lastrowid

    def record_report(self, rid, station_id, rtype, note=None):
        """D22: the image and the response go to the review queue; 'lamp_not_detected' also asks for an immediate notification of the engineer."""
        notify = int(rtype == "lamp_not_detected")
        with self.lock, self._conn() as c:
            row = c.execute("SELECT * FROM requests WHERE request_id = ?", (rid,)).fetchone()
            cur = c.execute("INSERT INTO reports(request_id, ts, station_id, type, note, notify) VALUES(?,?,?,?,?,?)", (rid, _now(), station_id, rtype, note, notify))
            self._retain(c, row)
            return cur.lastrowid, bool(notify)

    def record_display(self, station_id, display_id=None):
        """'Display finished' (productivity of the admin dashboard): one row per disassembled display. Station level only: no operator, no image."""
        ts = _now()
        with self.lock, self._conn() as c:
            cur = c.execute("INSERT INTO display_events(ts, station_id, display_id) VALUES(?,?,?)", (ts, station_id, display_id))
            return cur.lastrowid, ts

    def purge_expired(self, now=None):
        """Delete the raw images of requests older than the retention period (D21). Rows are kept; retained requests keep their copy in review/."""
        now = now or datetime.now(timezone.utc)
        limit = (now - self.retention).strftime("%Y-%m-%dT%H:%M:%SZ")
        n = 0
        with self.lock, self._conn() as c:
            for r in c.execute("SELECT request_id, image_path, depth_path FROM requests WHERE images_deleted = 0 AND ts < ?", (limit,)).fetchall():
                for k in ("image_path", "depth_path"):
                    if r[k]:
                        (self.dir / r[k]).unlink(missing_ok=True)
                c.execute("UPDATE requests SET images_deleted = 1 WHERE request_id = ?", (r["request_id"],))
                n += 1
        return n

    def recent(self, limit=20):
        with self._conn() as c:
            return {
                "requests": c.execute("SELECT request_id, ts, station_id, mode, model_size, hazard_present, images_deleted, retained FROM requests ORDER BY ts DESC, rowid DESC LIMIT ?", (limit,)).fetchall(),
                "decisions": c.execute("SELECT id, request_id, ts, station_id, decision, note FROM hazard_decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall(),
                "reports": c.execute("SELECT id, request_id, ts, station_id, type, notify, status, note FROM reports ORDER BY id DESC LIMIT ?", (limit,)).fetchall()}
