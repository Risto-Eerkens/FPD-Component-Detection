"""Notifications of the admin site: things that need an administrator's attention"""
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

_lock = threading.Lock()
RATE_PER_MIN = 5       # requests accepted per minute, from anyone (the route has no token: it only makes a notice)
SAME_PC_S = 60         # the same PC (address) counts once a minute
MAX_OPEN = 20          # open notices at the same time
from fada_common.names import clean_pc   # shared with the station side (fada_common/central_link.py)

KEEP_DAYS = 7


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def suggest_name(pc):
    """A station name made from the PC name (lower-case letters, digits, - and _, 2 to 32 characters), to fill the create form"""
    n = re.sub(r"[^a-z0-9_-]+", "-", (pc or "").lower()).strip("-_")[:32].strip("-_")
    return n if len(n) >= 2 else ""


class Notifications:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._c() as c:
            c.executescript("CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, epoch REAL NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL DEFAULT '', ip TEXT, pc TEXT);"
                            "CREATE TABLE IF NOT EXISTS notification_reads(username TEXT NOT NULL, nid INTEGER NOT NULL, ts TEXT NOT NULL, PRIMARY KEY(username, nid));"
                            "CREATE TABLE IF NOT EXISTS notification_done(nid INTEGER PRIMARY KEY, station TEXT NOT NULL, ts TEXT NOT NULL, username TEXT);"
                            "CREATE TRIGGER IF NOT EXISTS notif_no_update BEFORE UPDATE ON notifications BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS notif_no_delete BEFORE DELETE ON notifications BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS notifd_no_update BEFORE UPDATE ON notification_done BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS notifd_no_delete BEFORE DELETE ON notification_done BEGIN SELECT RAISE(ABORT, 'append-only'); END;")
            if "pc" not in {r["name"] for r in c.execute("PRAGMA table_info(notifications)")}:   # a database made before the PC name existed
                c.execute("ALTER TABLE notifications ADD COLUMN pc TEXT")

    def _c(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def add_token_request(self, pc, ip, now=None):
        """'requested', 'already_requested' or 'try_later'"""
        now = now or time.time()
        with _lock, self._c() as c:
            if c.execute("SELECT COUNT(*) FROM notifications WHERE kind='token_request' AND epoch > ?", (now - 60,)).fetchone()[0] >= RATE_PER_MIN:
                return "try_later"
            if c.execute("SELECT 1 FROM notifications n WHERE n.kind='token_request' AND n.ip=? AND n.epoch > ? AND n.id NOT IN (SELECT nid FROM notification_done)", (ip, now - SAME_PC_S)).fetchone():
                return "already_requested"
            if c.execute("SELECT COUNT(*) FROM notifications n WHERE n.kind='token_request' AND n.epoch > ? AND n.id NOT IN (SELECT nid FROM notification_done)", (now - KEEP_DAYS * 86400,)).fetchone()[0] >= MAX_OPEN:
                return "try_later"
            c.execute("INSERT INTO notifications(ts, epoch, kind, name, ip, pc) VALUES(?,?,?,?,?,?)", (_iso(now), now, "token_request", "", ip, clean_pc(pc)))
        return "requested"

    def add_model_refused(self, station_id, action, version, size, now=None):
        """The operator of a station said No to a model order too many times: the order stopped. (name = the station, pc = what was refused)"""
        now = now or time.time()
        what = f"{'roll back to' if action == 'rollback' else 'new model'} {version}" + (f" ({size})" if size else "")
        with _lock, self._c() as c:
            c.execute("INSERT INTO notifications(ts, epoch, kind, name, ip, pc) VALUES(?,?,?,?,?,?)", (_iso(now), now, "model_refused", station_id, "", what))

    def get(self, nid):
        with self._c() as c:
            r = c.execute("SELECT n.*, d.station FROM notifications n LEFT JOIN notification_done d ON d.nid = n.id WHERE n.id=?", (nid,)).fetchone()
        return self._row(r, set()) if r else None

    @staticmethod
    def _row(r, read):
        return {"id": r["id"], "ts": r["ts"].replace("T", " ").rstrip("Z")[:16], "kind": r["kind"], "ip": r["ip"] or "", "pc": r["pc"] or "", "station": r["station"] or "",
                "done": bool(r["station"]), "unread": r["id"] not in read, "name": r["name"]}

    def items(self, user, now=None, limit=50):
        now = now or time.time()
        with self._c() as c:
            read = {r["nid"] for r in c.execute("SELECT nid FROM notification_reads WHERE username=?", (user,))}
            rows = c.execute("SELECT n.*, d.station FROM notifications n LEFT JOIN notification_done d ON d.nid = n.id WHERE n.epoch > ? ORDER BY n.id DESC LIMIT ?", (now - KEEP_DAYS * 86400, limit)).fetchall()
        return [self._row(r, read) for r in rows]

    def unread(self, user, now=None):
        return sum(1 for i in self.items(user, now) if i["unread"] and not i["done"])

    def mark_read(self, user, now=None):
        """Marks everything this user can see as read."""
        ts = _iso(now or time.time())
        with _lock, self._c() as c:
            for i in self.items(user, now):
                c.execute("INSERT OR IGNORE INTO notification_reads(username, nid, ts) VALUES(?,?,?)", (user, i["id"], ts))

    def mark_done(self, nid, station, user):
        """The root generated the token for this request: the notice is answered (it keeps the name given to the station)."""
        with _lock, self._c() as c:
            c.execute("INSERT OR IGNORE INTO notification_done(nid, station, ts, username) VALUES(?,?,?,?)", (nid, station, _iso(time.time()), user))
