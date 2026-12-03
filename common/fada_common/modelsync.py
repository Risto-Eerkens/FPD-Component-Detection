"""Model distribution (D12): the central server hands a model version to a station, the station fetches it and switches when it says it is ready"""
import hashlib
import hmac
import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from fada_common.auth import load_stations

POLL_SECONDS = 30
EXPIRE_HOURS = 24
MAX_REFUSALS = 5                                   # the operator said No this many times: the order stops
STUCK_HOURS = 1                                    # an order handed over but with no news for this long is failed
OPEN = ("pending", "sent", "downloading")          # an order that is not finished
FINAL = ("active", "failed", "cancelled", "refused")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,59}$")
MODEL_FILE = "model.pt"

SCHEMA = """
CREATE TABLE IF NOT EXISTS station_state(station_id TEXT PRIMARY KEY, ts TEXT NOT NULL, ready INTEGER NOT NULL, model_name TEXT, model_version TEXT, model_sha256 TEXT, free_mb REAL);
CREATE TABLE IF NOT EXISTS commands(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, station_id TEXT NOT NULL, action TEXT NOT NULL, name TEXT NOT NULL, version TEXT NOT NULL,
  size TEXT, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, created_by TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, ts_update TEXT NOT NULL, scheduled_for TEXT);
CREATE TABLE IF NOT EXISTS command_events(id INTEGER PRIMARY KEY AUTOINCREMENT, command_id INTEGER NOT NULL REFERENCES commands(id), ts TEXT NOT NULL, status TEXT NOT NULL, detail TEXT);
CREATE TRIGGER IF NOT EXISTS cmd_events_no_update BEFORE UPDATE ON command_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS cmd_events_no_delete BEFORE DELETE ON command_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS commands_no_delete BEFORE DELETE ON commands BEGIN SELECT RAISE(ABORT, 'append-only'); END;
"""


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ModelStore:
    """data/model_store/<version>/model.pt + model.yaml (name, version, size, map50, sha256, bytes)"""
    def __init__(self, root):
        self.root = Path(root)

    def versions(self):
        out = []
        for f in sorted(self.root.glob("*/model.yaml")) if self.root.exists() else []:
            try:
                m = yaml.safe_load(f.read_text()) or {}
                if VERSION_RE.match(str(m.get("version", ""))) and (f.parent / MODEL_FILE).exists() and f.parent.name in (str(m["version"]), f"{m['version']}--{m.get('size')}"):
                    out.append({"name": str(m["name"]), "version": str(m["version"]), "size": m.get("size"), "map50": m.get("map50"),
                                "sha256": str(m["sha256"]), "bytes": int(m["bytes"]), "dir": f.parent.name})
            except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError):
                continue
        return out

    def get(self, version, size=None):
        """size None = the only model of that version (the first one if there are two)."""
        return next((m for m in self.versions() if m["version"] == version and size in (None, m["size"])), None)

    def path(self, version, size=None):
        m = self.get(version, size)
        return self.root / m["dir"] / MODEL_FILE if m else None


class ModelSync:
    def __init__(self, data_dir, stations_file):
        self.data_dir, self.stations_file = Path(data_dir), Path(stations_file)
        self.db = self.data_dir / "modelsync.db"
        self.store = ModelStore(self.data_dir / "model_store")
        self.lock = threading.Lock()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            if "scheduled_for" not in [r["name"] for r in c.execute("PRAGMA table_info(commands)")]:   # database made before scheduling existed
                c.execute("ALTER TABLE commands ADD COLUMN scheduled_for TEXT")
            if "refusals" not in [r["name"] for r in c.execute("PRAGMA table_info(commands)")]:
                c.execute("ALTER TABLE commands ADD COLUMN refusals INTEGER NOT NULL DEFAULT 0")
            for col in ("replaced_name", "replaced_version"):   # the model the order replaced: what a roll back goes to
                if col not in [r["name"] for r in c.execute("PRAGMA table_info(commands)")]:
                    c.execute(f"ALTER TABLE commands ADD COLUMN {col} TEXT")
            if "models_json" not in [r["name"] for r in c.execute("PRAGMA table_info(station_state)")]:   # database made before the two models were reported
                c.execute("ALTER TABLE station_state ADD COLUMN models_json TEXT")

    def _conn(self):
        c = sqlite3.connect(self.db, timeout=10, isolation_level=None)   # explicit transactions below
        c.row_factory = sqlite3.Row
        return c

    # ---- signature ----
    def sign(self, station_id, cmd):
        v = (load_stations(self.stations_file).get(station_id) or {}).get("token_sha256", "")
        msg = "|".join(str(x) for x in (cmd["id"], cmd["action"], cmd["name"], cmd["version"], cmd["sha256"], station_id)).encode()
        return hmac.new(v.encode(), msg, hashlib.sha256).hexdigest()

    # ---- station state ----
    def heartbeat(self, station_id, ready, model, free_mb, models=None):
        """model: the one the station runs now. models: {size: {name, version, sha256}} of every model it holds."""
        m = model or {}
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO station_state(station_id, ts, ready, model_name, model_version, model_sha256, free_mb, models_json) VALUES(?,?,?,?,?,?,?,?) "
                      "ON CONFLICT(station_id) DO UPDATE SET ts=excluded.ts, ready=excluded.ready, model_name=excluded.model_name, model_version=excluded.model_version, "
                      "model_sha256=excluded.model_sha256, free_mb=excluded.free_mb, models_json=excluded.models_json",
                      (station_id, _now(), int(bool(ready)), m.get("name"), m.get("version"), m.get("sha256"), free_mb, json.dumps(models) if models else None))

    def models_of(self, station_id):
        """{size: {name, version, ...}} as last reported by the station ({} for a station that does not report them)."""
        r = self.state(station_id)
        try:
            d = json.loads(r["models_json"] or "{}") if r else {}
        except ValueError:
            d = {}
        return d if isinstance(d, dict) else {}

    def state(self, station_id):
        with self._conn() as c:
            return c.execute("SELECT * FROM station_state WHERE station_id=?", (station_id,)).fetchone()

    # ---- orders ----
    def _event(self, c, cid, status, detail):
        c.execute("INSERT INTO command_events(command_id, ts, status, detail) VALUES(?,?,?,?)", (cid, _now(), status, detail))

    def _set(self, c, cid, status, detail=None):
        c.execute("UPDATE commands SET status=?, detail=?, ts_update=? WHERE id=?", (status, detail, _now(), cid))
        self._event(c, cid, status, detail)

    def get(self, cid):
        with self._conn() as c:
            return c.execute("SELECT * FROM commands WHERE id=?", (cid,)).fetchone()

    def open_for(self, station_id):
        with self._conn() as c:
            return c.execute("SELECT * FROM commands WHERE station_id=? AND status IN ('pending','sent','downloading') ORDER BY id DESC LIMIT 1", (station_id,)).fetchone()

    def latest_per_size(self, station_id):
        """The last order of each size, small first."""
        with self._conn() as c:
            return c.execute("SELECT * FROM commands WHERE id IN (SELECT MAX(id) FROM commands WHERE station_id=? GROUP BY COALESCE(size, '')) ORDER BY COALESCE(size, '')", (station_id,)).fetchall()

    def latest_for(self, station_id):
        with self._conn() as c:
            return c.execute("SELECT * FROM commands WHERE station_id=? ORDER BY id DESC LIMIT 1", (station_id,)).fetchone()

    def create(self, station_id, action, version, admin, scheduled_for=None, size=None):
        """scheduled_for: UTC 'YYYY-MM-DDTHH:MM:SSZ' or None (now). Raises ValueError (message for the page) when the order cannot be made."""
        self.expire_all()
        if action not in ("install", "rollback"):
            raise ValueError("unknown action")
        if size is None and len([v for v in self.store.versions() if v["version"] == version]) > 1:
            raise ValueError(f"version {version} exists for both sizes: say which one")
        m = self.store.get(version, size)
        if m is None:
            raise ValueError(f"version {version} is not in the model store")
        with self.lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                if c.execute("SELECT 1 FROM commands WHERE station_id=? AND status IN ('pending','sent','downloading') AND (size IS ? OR size IS NULL OR ? IS NULL)", (station_id, m["size"], m["size"])).fetchone():
                    raise ValueError("this station already has an order in progress for this model size: wait for it or cancel it")
                now = _now()
                cur = c.execute("INSERT INTO commands(ts, station_id, action, name, version, size, sha256, bytes, created_by, status, ts_update, scheduled_for) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                (now, station_id, action, m["name"], m["version"], m["size"], m["sha256"], m["bytes"], admin, "pending", now, scheduled_for))
                self._event(c, cur.lastrowid, "pending", f"{action} {version} by {admin}" + (f", scheduled for {scheduled_for}" if scheduled_for else ""))
                c.execute("COMMIT")
                return cur.lastrowid
            except Exception:
                c.execute("ROLLBACK")
                raise

    def expire_all(self):
        """A pending order that nobody picked up EXPIRE_HOURS after its time (scheduled time, else creation) becomes failed."""
        limit = (datetime.now(timezone.utc) - timedelta(hours=EXPIRE_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            for r in c.execute("SELECT id FROM commands WHERE status='pending' AND COALESCE(scheduled_for, ts) < ?", (limit,)).fetchall():
                self._set(c, r["id"], "failed", f"expired: the station did not pick it up within {EXPIRE_HOURS} h")
            stuck = (datetime.now(timezone.utc) - timedelta(hours=STUCK_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
            for r in c.execute("SELECT id FROM commands WHERE status IN ('sent','downloading') AND ts_update < ?", (stuck,)).fetchall():
                self._set(c, r["id"], "failed", f"no news from the station for {STUCK_HOURS} h")
            c.execute("COMMIT")

    def cancel(self, cid):
        with self.lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT status FROM commands WHERE id=?", (cid,)).fetchone()
            if row is None or row["status"] not in ("pending", "sent"):
                c.execute("ROLLBACK")
                raise ValueError("only an order that the station has not started yet can be cancelled")
            self._set(c, cid, "cancelled", "cancelled by an admin")
            c.execute("COMMIT")

    def deliver(self, station_id, ready, model, free_mb, models=None, postponed=()):
        """Called by /v1/station/ready AFTER the heartbeat"""
        self.expire_all()
        skip = set(postponed or ())   # orders the operator said No to, until the next FPD is finished
        with self.lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            due = c.execute("SELECT * FROM commands WHERE station_id=? AND status IN ('pending','sent') AND (scheduled_for IS NULL OR scheduled_for <= ?) ORDER BY id",
                            (station_id, _now())).fetchall()
            due = [r for r in due if r["id"] not in skip and (ready or r["action"] == "rollback")]   # a roll back does not wait for the end of the FPD
            running = (model or {}).get("size")   # the size the station is using now goes first
            row = min(due, key=lambda r: (r["status"] != "sent", r["size"] != running, r["id"]), default=None)
            if row is None:
                c.execute("COMMIT")
                return None
            def fail(why):
                self._set(c, row["id"], "failed", why); c.execute("COMMIT"); return None
            p = self.store.path(row["version"], row["size"])
            if p is None:
                return fail("the version is no longer in the model store")
            if p.stat().st_size != row["bytes"] or sha256_file(p) != row["sha256"]:
                return fail("the file in the model store does not match its recorded SHA-256")
            held = (models or {}).get(row["size"]) or model
            if held and held.get("sha256") == row["sha256"] and held.get("version") in (None, row["version"]):   # same file AND same name
                self._set(c, row["id"], "active", "the station already runs this version"); c.execute("COMMIT"); return None
            if free_mb is not None and free_mb < 2 * row["bytes"] / 1e6 + 50:
                return fail(f"not enough free disk space on the station ({free_mb:.0f} MB free, about {2 * row['bytes'] / 1e6 + 50:.0f} MB needed)")
            if row["status"] == "pending":
                self._set(c, row["id"], "sent", "waiting for the operator's approval")
                if held and held.get("version") != row["version"] and (row["size"] in (models or {}) or (model or {}).get("size") in (None, row["size"])):
                    c.execute("UPDATE commands SET replaced_name=?, replaced_version=? WHERE id=?", (held.get("name"), held.get("version"), row["id"]))
            c.execute("COMMIT")
        cmd = {"id": row["id"], "action": row["action"], "name": row["name"], "version": row["version"], "sha256": row["sha256"]}
        return {"id": row["id"], "action": row["action"], "model": {"name": row["name"], "version": row["version"], "size": row["size"], "sha256": row["sha256"], "bytes": row["bytes"]},
                "signature": self.sign(station_id, cmd), "download": f"/v1/station/command/{row['id']}/model", "queued": len(due) - 1,
                "pending": [{"id": r["id"], "action": r["action"], "size": r["size"], "version": r["version"]} for r in [row] + [r for r in due if r["id"] != row["id"]]]}

    def result(self, cid, status, detail):
        """status: postponed (the operator said No) | downloading | active | failed"""
        with self.lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT status, refusals FROM commands WHERE id=?", (cid,)).fetchone()
            if status == "postponed" and row is not None and row["status"] in ("pending", "sent"):
                n = row["refusals"] + 1
                new = "refused" if n >= MAX_REFUSALS else "pending"
                c.execute("UPDATE commands SET refusals=? WHERE id=?", (n, cid))
                self._set(c, cid, new, f"refused by the operator {n} times" if new == "refused" else f"postponed by the operator ({n} of {MAX_REFUSALS})")
                c.execute("COMMIT")
                return new
            if row is None or status == "postponed" or row["status"] not in ("sent", "downloading"):
                c.execute("ROLLBACK")
                raise ValueError(f"the order is {row['status'] if row else 'unknown'}: no result expected")
            self._set(c, cid, status, (detail or "")[:300] or None)
            if status == "active":   # the table shows the new model at once (the next 'ready' call confirms it)
                o = c.execute("SELECT station_id, name, version, sha256, size FROM commands WHERE id=?", (cid,)).fetchone()
                st = c.execute("SELECT model_name, models_json FROM station_state WHERE station_id=?", (o["station_id"],)).fetchone()
                held = json.loads(st["models_json"] or "{}") if st else {}
                if o["size"] in held:   # a station with two models
                    same = st["model_name"] == held[o["size"]].get("name")
                    held[o["size"]] = {"name": o["name"], "version": o["version"], "sha256": o["sha256"]}
                    c.execute("UPDATE station_state SET models_json=? WHERE station_id=?", (json.dumps(held), o["station_id"]))
                else:
                    same = True
                if same:
                    c.execute("UPDATE station_state SET model_name=?, model_version=?, model_sha256=? WHERE station_id=?", (o["name"], o["version"], o["sha256"], o["station_id"]))
            c.execute("COMMIT")
            return status

    def finished_versions(self, station_id):
        """Versions this station switched to through an order (status active) and the ones those orders replaced, newest first: [(ts, name, version, size)]"""
        with self._conn() as c:
            rows = c.execute("SELECT ts_update, name, version, size, replaced_name, replaced_version FROM commands WHERE station_id=? AND status='active' ORDER BY id DESC", (station_id,)).fetchall()
        out = []
        for r in rows:
            out.append((r["ts_update"], r["name"], r["version"], r["size"]))
            if r["replaced_version"]:
                out.append((r["ts_update"], r["replaced_name"], r["replaced_version"], r["size"]))
        return out

    def events(self, cid):
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT ts, status, detail FROM command_events WHERE command_id=? ORDER BY id", (cid,))]
