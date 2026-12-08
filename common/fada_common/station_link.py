"""STATION: the link to the central server, one background thread"""
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import httpx
from fastapi import Depends, Request
from starlette.concurrency import run_in_threadpool

from fada_common.auth import revoke_station
from fada_common.central_link import current_url
from fada_common import tls
from fada_common.errors import ApiError
from fada_common.model_update import ModelUpdater
from fada_common.sample_link import SampleUploader

MAX_MODEL_BYTES = 800 * 1024 * 1024

POLL_S = 30
ASK_POLL_S = 3
BATCH = 500
# (kind, table, id column, columns sent)
TABLES = (("request", "requests", "rowid", ("request_id", "ts", "mode", "model_name", "model_version", "model_size", "hazard_present", "response_json")),
          ("decision", "hazard_decisions", "id", ("request_id", "ts", "decision", "note")),
          ("report", "reports", "id", ("request_id", "ts", "type", "note")),
          ("display", "display_events", "id", ("ts", "display_id")))


class StationLink(SampleUploader):
    def __init__(self, settings, store, models, updater=None):
        super().__init__(settings, store)
        self.models = models   # config.yaml models: size -> ModelCfg
        self.updater = updater   # receives new models
        self.sent_ready = None   # what the last call told the server
        self.link_file = Path(settings.data_dir) / "central_state.json"
        self.state_now, self.message = "unknown", ""

    # ---- what was already sent / accepted ----
    def _memory(self):
        try:
            d = json.loads(self.link_file.read_text())
        except (OSError, ValueError):
            d = {}
        d.setdefault("accepted", []); d.setdefault("cursor", {})
        return d

    def _save(self, d):
        self.link_file.parent.mkdir(parents=True, exist_ok=True)
        self.link_file.write_text(json.dumps(d))

    def _db(self):
        c = sqlite3.connect(Path(self.settings.data_dir) / "trace.db", timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _set(self, state, message=""):
        self.state_now, self.message = state, message
        return state

    def heartbeat(self, url, token):
        """connected | refused | unreachable | error. A token that THIS server accepted before and refuses now was revoked: the station stops accepting it too."""
        last = None
        with self._db() as c:
            last = c.execute("SELECT model_name, model_version FROM requests WHERE station_id = ? ORDER BY rowid DESC LIMIT 1", (self.station,)).fetchone()
        m = self.models.get("x") or next(iter(self.models.values()), None)
        model = ({"name": last["model_name"], "version": last["model_version"]} if last and last["model_name"] else {"name": m.name, "version": m.version}) if (m or last) else None
        body = {"ready": False, "model": model, "free_mb": shutil.disk_usage(self.settings.data_dir).free / 1e6}
        up = self.updater
        if up:
            up.flush_reports(url, token)
            body.update(ready=up.ready(self.station), model=up.running() or model, models=up.report_models() or None, postponed=up.postponed(self.station) or None)
            self.sent_ready = body["ready"]
        try:
            r = httpx.post(url + "/v1/station/ready", json=body, headers={"Authorization": "Bearer " + token}, timeout=10, verify=tls.station_context(self.settings.data_dir))
        except httpx.HTTPError:
            return self._set("unreachable", "the central server cannot be reached")
        key = hashlib.sha256(f"{url}|{token}".encode()).hexdigest()
        mem = self._memory()
        if r.status_code == 200:
            if key not in mem["accepted"]:
                mem["accepted"].append(key); self._save(mem)
            if up:
                try:
                    cmd = r.json().get("command")
                except (ValueError, AttributeError):
                    cmd = None
                if cmd:
                    up.handle(cmd, url, token, self.station)
                elif not up.busy():
                    up.no_order()
            return self._set("connected")
        if r.status_code in (401, 403):
            if key in mem["accepted"]:
                revoke_station(self.settings.stations_file, self.station)
                self.token = None
                return self._set("revoked", "the central server revoked the token of this station")
            return self._set("refused", "the central server does not know the token of this station")
        return self._set("error", f"the central server answered {r.status_code}")

    # ---- records ----
    def _image(self, rid):
        d = Path(self.settings.data_dir)
        for folder, only in ((d / "review" / rid, None), (d / "trace" / "images", rid)):
            if folder.is_dir():
                for f in sorted(folder.iterdir()):
                    if f.suffix.lower() in (".jpg", ".jpeg", ".png") and "_depth" not in f.stem and (only is None or f.stem == only):
                        return f
        return None

    def _rows(self, c, table, idcol, cols, after):
        return c.execute(f"SELECT {idcol} AS origin_id, {', '.join(cols)} FROM {table} WHERE {idcol} > ? AND station_id = ? ORDER BY {idcol} LIMIT {BATCH}", (after, self.station)).fetchall()

    def waiting(self):
        """How many records and photos are not on the chosen server yet."""
        url = current_url(self.settings)[0]
        if not self.station:
            return 0
        cur = self._memory()["cursor"].get(f"{url}|{self.station}", {})
        with self._db() as c:
            n = sum(c.execute(f"SELECT COUNT(*) FROM {t} WHERE {i} > ? AND station_id = ?", (cur.get(k, 0), self.station)).fetchone()[0] for k, t, i, _ in TABLES)
        return n + len(self.pending())

    def send_records(self, url, token):
        """Sends the new records, requests first (the others refer to them). Returns False when it had to stop."""
        mem = self._memory()
        cur = mem["cursor"].setdefault(f"{url}|{self.station}", {})
        for kind, table, idcol, cols in TABLES:
            with self._db() as c:
                rows = self._rows(c, table, idcol, cols, cur.get(kind, 0))
            for row in rows:
                d = dict(row)
                files = None
                if kind in ("decision", "report") or (kind == "request" and d.get("hazard_present")):
                    f = self._image(d["request_id"])
                    if f is not None:
                        files = {"image": (f.name, f.read_bytes())}
                try:
                    r = httpx.post(url + "/v1/station/event", data={"kind": kind, "meta": json.dumps(d)}, files=files, headers={"Authorization": "Bearer " + token}, timeout=30, verify=tls.station_context(self.settings.data_dir))
                except httpx.HTTPError:
                    self._set("unreachable", "the central server cannot be reached")
                    return False
                if r.status_code != 200:
                    try:
                        why = str(r.json().get("message"))
                    except (ValueError, AttributeError):
                        why = f"HTTP {r.status_code}"
                    if not (r.status_code == 400 and why.startswith("event:")):   # unknown token, old server, server error: tried again later
                        self._set("error", "the server did not take a record: " + why)
                        return False
                    print(f"a {kind} record was refused by the server and is skipped: {why}", flush=True)
                cur[kind] = row["origin_id"]
                self._save(mem)
        return True

    def cycle(self):
        """One round; returns the state."""
        url, token = current_url(self.settings)[0].rstrip("/"), self.token
        if not url:
            return self._set("no_server", "no central server chosen")
        if not token:
            return self._set("unknown", "waiting for the operator window")
        with self.lock:
            if self.heartbeat(url, token) != "connected":
                return self.state_now
            if not self.send_records(url, token):
                return self.state_now
        self.flush()
        return self.state_now

    def start(self):
        import threading

        def loop():
            while not self.stopped:
                wait = POLL_S
                if self.updater and self.station:
                    left = self.updater.seconds_to_ready(self.station)
                    if left is not None and (left > 0 or self.sent_ready is False):   # ask again as soon as the station becomes ready
                        wait = min(POLL_S, left + 1)
                if self.updater and self.updater.ask:
                    wait = min(wait, ASK_POLL_S)   # a question is on the screen: hear quickly about a cancel on the site
                self.wake.wait(wait)
                self.wake.clear()
                try:
                    self.cycle()
                    if len(self.pending()) == 0 and self.waiting() > 0 and self.state_now == "connected":
                        self.wake.set()   # more than one batch waiting
                except Exception as e:   # the link must survive anything
                    print(f"link to the central server: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()


def install_link(app, settings, store, station, detector=None, infer_lock=None):
    updater = None
    if detector is not None and hasattr(detector, "load_candidate"):
        updater = ModelUpdater(settings, detector, infer_lock, store)
    link = StationLink(settings, store, settings.models, updater)
    if updater:
        updater.wake = link.wake.set

    @app.get("/v1/station/update", include_in_schema=False)
    def update_state(hold: bool = False, _: str = Depends(station)):
        return updater.status(hold) if updater else {"active": False, "action": None, "progress": None, "notice": None, "question": None}

    @app.post("/v1/station/update/answer", include_in_schema=False)
    def update_answer(body: dict, _: str = Depends(station)):
        if updater:
            updater.answer(body.get("yes") is not False)
        return {"ok": True}

    @app.post("/v1/station/update/seen", include_in_schema=False)
    def update_seen(body: dict, _: str = Depends(station)):
        if updater:
            updater.seen(str(body.get("id", "")))
        return {"ok": True}

    @app.post("/v1/station/models/{size}", include_in_schema=False)
    async def load_model_file(size: str, request: Request, _: str = Depends(station)):
        """The operator chose a .pt file in Settings > Models: the raw file is the request body."""
        if updater is None or size not in ("s", "x"):
            raise ApiError("INVALID_INPUT", "the size must be s or x")
        tmp = Path(settings.data_dir) / "models" / f".incoming-{size}.pt"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        got = 0
        try:
            with open(tmp, "wb") as f:
                async for block in request.stream():
                    got += len(block)
                    if got > MAX_MODEL_BYTES:
                        raise ApiError("INVALID_INPUT", "the file is larger than 800 MB")
                    f.write(block)
            if got < 1_000_000:
                raise ApiError("INVALID_INPUT", "the file is too small to be a detection model")
            try:
                return await run_in_threadpool(updater.install_local, size, tmp)
            except ValueError as e:
                raise ApiError("INVALID_INPUT", str(e))
            except Exception as e:   # not a YOLO file, or it does not open
                raise ApiError("INVALID_INPUT", f"this file cannot be used as a detection model: {str(e)[:150]}")
        finally:
            tmp.unlink(missing_ok=True)

    @app.middleware("http")
    async def learn_token(request, call_next):
        response = await call_next(request)
        auth = request.headers.get("authorization", "")
        if response.status_code == 200 and auth.lower().startswith("bearer "):
            link.see(auth[7:].strip())
            if request.method == "POST" and not request.url.path.startswith("/v1/station/update/"):   # something happened: send it now
                link.wake.set()
        return response

    @app.get("/v1/station/link", include_in_schema=False)
    def link_state(_: str = Depends(station)):
        return {"server": current_url(settings)[0], "state": link.state_now, "message": link.message, "waiting": link.waiting()}

    link.start()
    app.state.uploader = link
    return link
