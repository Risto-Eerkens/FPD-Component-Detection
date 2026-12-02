"""CENTRAL SERVER: the records of the stations (detection requests, answers to lamp alerts, problem reports, 'display finished'), POST /v1/station/event"""
import json
import re

from fastapi import Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from fada_common import errors
from fada_common.trace import DECISIONS, REPORT_TYPES

KINDS = ("request", "decision", "report", "display")
MAX_IMAGE = 25 * 1024 * 1024
MAX_META = 600_000
ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
TS_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)$")


def _bad(text):
    raise errors.ApiError("INVALID_INPUT", "event: " + text)


def _text(v, n=500):
    return None if v is None or v == "" else str(v)[:n]


def _ext(raw):
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    return None


def ingest(trace, station_id, kind, d, image):
    """Stores one record of `station_id`. d: the fields the station sent. image: bytes of the request photo or None."""
    if kind not in KINDS:
        _bad("unknown kind")
    ts = str(d.get("ts", "")).replace("+00:00", "Z")
    if not TS_RE.match(ts):
        _bad("wrong time")
    ext = None
    if image is not None:
        ext = _ext(image) or _bad("the photo is not a JPEG or PNG")
    rid = str(d.get("request_id", ""))
    if kind != "display" and not ID_RE.match(rid):
        _bad("wrong request id")
    with trace.lock, trace._conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS station_events(station_id TEXT NOT NULL, kind TEXT NOT NULL, origin TEXT NOT NULL, UNIQUE(station_id, kind, origin))")
        row = None
        if kind != "display":
            row = c.execute("SELECT station_id, hazard_present FROM requests WHERE request_id = ?", (rid,)).fetchone()
            if row is not None and row["station_id"] != station_id:
                _bad("this request id belongs to another station")
        if kind == "request":
            try:
                resp = json.loads(d.get("response_json") or "")
                assert isinstance(resp, dict) and isinstance(resp.get("objects"), list) and isinstance(resp.get("hazard"), dict)
            except (ValueError, AssertionError, TypeError):
                _bad("wrong detection record")
            resp.update(station_id=station_id, request_id=rid)
            if row is None:
                c.execute("INSERT INTO requests(request_id, ts, station_id, mode, model_name, model_version, model_size, hazard_present, response_json, images_deleted) VALUES(?,?,?,?,?,?,?,?,?,1)",
                          (rid, ts, station_id, _text(d.get("mode"), 40) or "?", _text(d.get("model_name"), 80), _text(d.get("model_version"), 60), _text(d.get("model_size"), 8),
                           int(bool(d.get("hazard_present"))), json.dumps(resp)))
            new = row is None
        else:
            if kind != "display" and row is None:
                _bad("unknown request id")
            origin = f"{_text(d.get('origin_id'), 20)}|{ts}"
            new = c.execute("INSERT OR IGNORE INTO station_events(station_id, kind, origin) VALUES(?,?,?)", (station_id, kind, origin)).rowcount == 1
            if kind == "decision":
                if d.get("decision") not in DECISIONS:
                    _bad("unknown decision")
                if new:
                    c.execute("INSERT INTO hazard_decisions(request_id, ts, station_id, decision, note) VALUES(?,?,?,?,?)", (rid, ts, station_id, d["decision"], _text(d.get("note"))))
            elif kind == "report":
                if d.get("type") not in REPORT_TYPES:
                    _bad("unknown report type")
                if new:
                    c.execute("INSERT INTO reports(request_id, ts, station_id, type, note, notify) VALUES(?,?,?,?,?,?)",
                              (rid, ts, station_id, d["type"], _text(d.get("note")), int(d["type"] == "lamp_not_detected")))
            elif new:
                c.execute("INSERT INTO display_events(ts, station_id, display_id) VALUES(?,?,?)", (ts, station_id, _text(d.get("display_id"), 40)))
        if image is not None and kind != "display":
            folder = trace.review / rid
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (rid + ext)).write_bytes(image)
            full = c.execute("SELECT response_json FROM requests WHERE request_id = ?", (rid,)).fetchone()
            (folder / "response.json").write_text(full["response_json"])
            c.execute("UPDATE requests SET retained = 1 WHERE request_id = ?", (rid,))
    return {"stored": new}


def install_events(app, trace, station):
    @app.post("/v1/station/event", include_in_schema=False)
    async def station_event(kind: str = Form(...), meta: str = Form(...), image: UploadFile = File(None), station_id: str = Depends(station)):
        data = await image.read(MAX_IMAGE + 1) if image is not None else None
        if len(meta) > MAX_META or (data is not None and len(data) > MAX_IMAGE):
            _bad("too large")
        try:
            d = json.loads(meta)
            assert isinstance(d, dict)
        except (ValueError, AssertionError):
            _bad("meta must be a JSON object")
        return await run_in_threadpool(ingest, trace, station_id, kind, d, data)
