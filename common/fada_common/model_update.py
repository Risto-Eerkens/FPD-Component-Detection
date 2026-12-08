"""STATION: receives a new model (or a roll back) from the central server and switches to it"""
import csv
import dataclasses
import hashlib
import hmac
import json
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from fada_common import tls
from fada_common.modelsync import VERSION_RE, sha256_file
from fada_common.settings import ModelCfg

IDLE_S = 10             # after 'End FPD': this long before the operator is asked about a new model
APPROVE_S = 15          # the question answers Yes by itself after this long on the screen
UNSEEN_S = 20           # no operator window asked for the question: Yes after this long
NEXT_WAIT_S = 90        # between two orders of one round: longer than this without the next one ends the round
SIZES = ("s", "x")
TITLES = {"s": "Small model (s)", "x": "Large model (x)"}


def _state_file(data_dir):
    return Path(data_dir) / "models.json"


def _load(data_dir):
    try:
        d = json.loads(_state_file(data_dir).read_text())
        d = d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        d = {}
    d.setdefault("models", {}); d.setdefault("reports", []); d.setdefault("doing", None); d.setdefault("session", None); d.setdefault("notice", None); d.setdefault("postponed", {})
    return d


def apply_saved_models(settings):
    """At start-up, before the models are loaded: the models received from the server replace those of config.yaml"""
    models = dict(settings.models)
    for size, m in _load(settings.data_dir)["models"].items():
        try:
            path = Path(settings.data_dir) / "models" / Path(m["file"]).name
            if size in SIZES and path.is_file() and sha256_file(path) == m["sha256"]:
                models[size] = ModelCfg(str(m["name"]), str(m["version"]), path.resolve())
            else:
                print(f"the saved model {size} is missing or damaged: the model of config.yaml is used", flush=True)
        except (OSError, KeyError, TypeError):
            print(f"the saved model {size} cannot be read: the model of config.yaml is used", flush=True)
    return dataclasses.replace(settings, models=models)


class _Refused(Exception):
    """The server no longer expects this order (cancelled, expired): stop without reporting."""


class ModelUpdater:
    def __init__(self, settings, detector, infer_lock, dataset, wake=lambda: None):
        self.settings, self.detector, self.infer_lock, self.dataset, self.wake = settings, detector, infer_lock, dataset, wake
        self.lock = threading.RLock()
        self.thread = None
        self.progress = None            # what is being done now (for the operator window)
        self.ended = 0.0                # time.monotonic() of the end of the last order
        self.started = int(time.time())   # photos taken before this start do not keep the station busy: a station that opens is free
        self.ask = None                 # the question on the screen: {cmd, url, token, station, deadline, seen}
        self._sha = {}                  # (path, mtime, size) -> sha256
        d = _load(settings.data_dir)
        if d["doing"]:                  # the station stopped in the middle of an order
            o = d["doing"]
            d["reports"].append({"id": o["id"], "status": "failed", "detail": "the station was restarted during the update"})
            self._result(d, o, False, "the station was restarted during the update")
            d["doing"] = None
        self._finish(d)
        self._save(d)

    # ---- state file ----
    def _save(self, d):
        f = _state_file(self.settings.data_dir)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(f)

    @staticmethod
    def _result(d, order, ok, detail):
        s = d["session"] or {"action": order["action"], "total": 1, "results": [], "approved": []}
        s["results"].append({"size": order["size"], "version": order["version"], "ok": ok, "detail": detail})
        d["session"] = s

    @staticmethod
    def _finish(d):
        """The orders of this round are over: leave one message for the operator."""
        s = d["session"]
        if s and s["results"]:
            d["notice"] = {"id": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f"), "action": s["action"], "results": s["results"]}
        d["session"] = None

    # ---- what the station tells the server ----
    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def _file_sha(self, path):
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key not in self._sha:
            self._sha[key] = sha256_file(path)
        return self._sha[key]

    def report_models(self):
        """{size: {name, version, size, sha256}} of the models this station holds."""
        out = {}
        for size, m in list(self.settings.models.items()):
            if size in SIZES and m.weights.is_file():
                out[size] = {"name": m.name, "version": m.version, "size": size, "sha256": self._file_sha(m.weights)}
        return out

    def running(self):
        """The model in use now (what an automatic detection takes): the server sends the order of this size first."""
        held = self.report_models()
        try:
            size = self.detector.pick("auto")
        except Exception:
            size = None
        return held.get(size) or held.get("x") or held.get("s")

    def _query(self, sql, station_id):
        c = sqlite3.connect(Path(self.settings.data_dir) / "trace.db", timeout=10)
        try:
            return c.execute(sql, (station_id,)).fetchone()[0]
        finally:
            c.close()

    def seconds_to_ready(self, station_id):
        """0 = free now; a number = free after that many seconds; None = an FPD is in progress (until the operator presses 'End FPD').
        Only what happened since this station started counts: when the window opens the station is free, the first photo makes it busy."""
        if self.busy() or not hasattr(self.detector, "load_candidate"):
            return None
        if self.dataset.csv.exists():   # saved photos whose FPD is not finished
            with open(self.dataset.csv, newline="") as f:
                since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(self.started))   # capture_datetime is UTC
                if any(r["station_id"] == station_id and not r["display_id"] and (r.get("capture_datetime") or "") >= since for r in csv.DictReader(f)):
                    return None
        try:
            done = self._query("SELECT MAX(ts) FROM display_events WHERE station_id=?", station_id)
            last = self._query("SELECT MAX(ts) FROM requests WHERE station_id=?", station_id)
            if last and last < time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started)):
                last = None   # before this start
        except sqlite3.Error:
            return None
        if last and (not done or last > done):
            return None
        if not done:
            return 0.0   # nothing was ever started
        age = (datetime.now(timezone.utc) - datetime.strptime(done, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds()
        return max(0.0, IDLE_S - age)

    def ready(self, station_id):
        return self.seconds_to_ready(station_id) == 0

    def _finished_count(self, station_id):
        try:
            return self._query("SELECT COUNT(*) FROM display_events WHERE station_id=?", station_id)
        except sqlite3.Error:
            return 0

    def postponed(self, station_id):
        """The orders the operator said No to and that are not to be asked yet: until another FPD is finished and the station is free again."""
        with self.lock:
            d = _load(self.settings.data_dir)
            if not d["postponed"]:
                return []
            done, free = self._finished_count(station_id), self.ready(station_id)
            keep = {k: n for k, n in d["postponed"].items() if not (done > n and free)}
            if keep != d["postponed"]:
                d["postponed"] = keep
                self._save(d)
            return [int(k) for k in keep]

    # ---- talking to the server ----
    def _post(self, url, token, cid, status, detail=None):
        return httpx.post(f"{url}/v1/station/command/{int(cid)}/result", json={"status": status, "detail": detail and detail[:300]},
                          headers={"Authorization": "Bearer " + token}, timeout=15, verify=tls.station_context(self.settings.data_dir))

    def flush_reports(self, url, token):
        """Sends the results that did not reach the server (network down when the update ended)."""
        with self.lock:
            d = _load(self.settings.data_dir)
            keep = []
            for r in d["reports"]:
                try:
                    code = self._post(url, token, r["id"], r["status"], r["detail"]).status_code
                    if code not in (200, 400, 403):   # 400 / 403: the server does not expect it any more
                        keep.append(r)
                except httpx.HTTPError:
                    keep.append(r)
            if keep != d["reports"]:
                d["reports"] = keep
                self._save(d)

    def no_order(self):
        """The server has nothing for us: drop the question (the order was cancelled, or the operator started an FPD) and close the round."""
        with self.lock:
            if self.busy():
                return
            self.ask = None
            d = _load(self.settings.data_dir)
            if d["session"]:
                self._finish(d)
                self._save(d)

    def handle(self, cmd, url, token, station_id):
        """An order came with the answer of /v1/station/ready: ask the operator, or do it at once when it was already approved (the second model of a round)."""
        with self.lock:
            if self.busy():
                return
            session = _load(self.settings.data_dir)["session"]
            if session and cmd.get("id") in session.get("approved", []):
                self._start(cmd, url, token, station_id)
                return
            if self.seconds_to_ready(station_id):   # 'End FPD' was just pressed
                return
            if self.ask and self.ask["cmd"].get("id") == cmd.get("id"):
                self.ask.update(cmd=cmd, url=url, token=token)
                return
            new = self.ask is None
            self.ask = {"cmd": cmd, "url": url, "token": token, "station": station_id, "deadline": time.monotonic() + UNSEEN_S, "seen": False}
            if new:
                threading.Thread(target=self._count_down, daemon=True).start()

    def _count_down(self):
        while True:
            with self.lock:
                if not self.ask:
                    return
                if time.monotonic() >= self.ask["deadline"]:
                    self.answer(True)
                    return
            time.sleep(0.2)

    def _start(self, cmd, url, token, station_id):
        self.thread = threading.Thread(target=self._run, args=(cmd, url, token, station_id), daemon=True)
        self.thread.start()

    @staticmethod
    def _orders(cmd):
        return cmd.get("pending") or [{"id": cmd["id"], "action": cmd.get("action"), "size": cmd["model"].get("size"), "version": cmd["model"].get("version")}]

    def answer(self, yes):
        """The operator's Yes / No (or the Yes of the count-down)."""
        with self.lock:
            a, self.ask = self.ask, None
            if not a:
                return
            cmd = a["cmd"]
            d = _load(self.settings.data_dir)
            ids = [int(o["id"]) for o in self._orders(cmd)]
            if yes:
                d["session"] = {"action": cmd.get("action"), "total": len(ids), "results": [], "approved": ids}
                d["notice"] = None
                for i in ids:
                    d["postponed"].pop(str(i), None)
                self._save(d)
                self.ended = time.monotonic()
                self._start(cmd, a["url"], a["token"], a["station"])
                return
            done = self._finished_count(a["station"])
            for i in ids:
                d["postponed"][str(i)] = done
                d["reports"].append({"id": i, "status": "postponed", "detail": None})
            self._save(d)
        threading.Thread(target=lambda: (self.flush_reports(a["url"], a["token"]), self.wake()), daemon=True).start()

    # ---- one order ----
    def _run(self, cmd, url, token, station_id):
        try:
            m = cmd["model"]
            order = {"id": int(cmd["id"]), "action": str(cmd["action"]), "size": str(m["size"]), "version": str(m["version"])}
        except (KeyError, TypeError, ValueError):
            print("model update: the order of the server cannot be read", flush=True)
            return
        queued = int(cmd.get("queued") or 0)
        with self.lock:
            d = _load(self.settings.data_dir)
            s = d["session"] or {"action": order["action"], "total": 0, "results": [], "approved": []}
            s["total"] = len(s["results"]) + 1 + queued
            d["session"], d["doing"], d["notice"] = s, order, None
            self._save(d)
        self.progress = {**order, "phase": "downloading", "done_bytes": 0, "total_bytes": int(m.get("bytes") or 0), "index": len(s["results"]) + 1, "total": s["total"]}
        tmp = Path(self.settings.data_dir) / "models" / "incoming.part.pt"
        ok, detail, silent = False, None, False
        try:
            self._install(cmd, order, url, token, station_id, tmp)
            ok = True
        except _Refused as e:
            detail, silent = str(e), True
        except Exception as e:   # anything: the old model stays and the server is told
            detail = str(e) or type(e).__name__
        finally:
            tmp.unlink(missing_ok=True)
        with self.lock:
            d = _load(self.settings.data_dir)
            if not silent:   # silent = cancelled on the server: nothing to report and nothing to tell the operator
                d["reports"].append({"id": order["id"], "status": "active" if ok else "failed", "detail": detail})
                self._result(d, order, ok, detail)
            d["doing"] = None
            if queued == 0:
                self._finish(d)
            self._save(d)
            self.progress = {**self.progress, "phase": "next"} if queued else None
            self.ended = time.monotonic()
        if not ok:
            print(f"model update {order['version']}: {detail}", flush=True)
        self.flush_reports(url, token)
        threading.Timer(0.5, self.wake).start()   # after this thread has ended: tell the server again / ask for the next order

    def _install(self, cmd, order, url, token, station_id, tmp):
        m = cmd["model"]
        key = hashlib.sha256(token.encode()).hexdigest()
        msg = "|".join(str(x) for x in (cmd["id"], cmd["action"], m["name"], m["version"], m["sha256"], station_id)).encode()
        if not hmac.compare_digest(hmac.new(key.encode(), msg, hashlib.sha256).hexdigest(), str(cmd.get("signature", ""))):
            raise ValueError("the order has no valid signature")
        size, version, total = order["size"], order["version"], int(m["bytes"])
        if size not in SIZES or not VERSION_RE.match(version):
            raise ValueError("the order has a wrong model size or version")
        try:
            r = self._post(url, token, order["id"], "downloading")
        except httpx.HTTPError:
            raise ValueError("the central server cannot be reached")
        if r.status_code in (400, 403):
            raise _Refused("the server cancelled this order")
        held = self.report_models().get(size)
        if held and held["sha256"] == m["sha256"] and self.settings.models[size].version == version:
            return   # this station already runs it
        tmp.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(tmp.parent).free < 2 * total + 50_000_000:
            raise ValueError("not enough free disk space on the station")
        h, got = hashlib.sha256(), 0
        try:
            with httpx.stream("GET", f"{url}/v1/station/command/{order['id']}/model", headers={"Authorization": "Bearer " + token},
                              timeout=httpx.Timeout(60, connect=10), verify=tls.station_context(self.settings.data_dir)) as r, open(tmp, "wb") as f:
                if r.status_code != 200:
                    raise ValueError(f"the download was refused (HTTP {r.status_code})")
                for block in r.iter_bytes(1 << 18):
                    got += len(block)
                    if got > total:
                        raise ValueError("the downloaded file is larger than the order says")
                    f.write(block); h.update(block)
                    self.progress["done_bytes"] = got
        except httpx.HTTPError:
            raise ValueError("the download was interrupted")
        if got != total or h.hexdigest() != m["sha256"]:
            raise ValueError("the SHA-256 of the downloaded file does not match the order")
        self.progress["phase"] = "checking"
        model, est = self.detector.load_candidate(tmp)
        final = tmp.parent / f"{size}-{version}.pt"
        tmp.replace(final)
        new = ModelCfg(str(m["name"]), version, final.resolve())
        with self.infer_lock:   # between two requests
            self.detector.replace(size, new, model, est)
            self.settings.models[size] = new
        with self.lock:
            d = _load(self.settings.data_dir)
            old = d["models"].get(size)
            d["models"][size] = {"name": new.name, "version": version, "file": final.name, "sha256": m["sha256"]}
            self._save(d)
        if old and Path(old["file"]).name != final.name:   # one received file per size
            (tmp.parent / Path(old["file"]).name).unlink(missing_ok=True)

    # ---- the operator window ----
    def install_local(self, size, tmp):
        """A model file chosen by the operator (not from the server). Same checks as a received model: it must open as a YOLO model with the class list of this station, and it runs test images."""
        if size not in SIZES:
            raise ValueError("the size must be s or x")
        if self.busy():
            raise ValueError("a model update from the server is running: try again when it ends")
        model, est = self.detector.load_candidate(tmp)
        version = "local-" + datetime.now().strftime("%Y%m%d-%H%M")
        final = Path(tmp).parent / f"{size}-{version}.pt"
        Path(tmp).replace(final)
        new = ModelCfg(f"yolo26{size}-seg", version, final.resolve())
        with self.infer_lock:
            self.detector.replace(size, new, model, est)
            self.settings.models[size] = new
        with self.lock:
            d = _load(self.settings.data_dir)
            old = d["models"].get(size)
            d["models"][size] = {"name": new.name, "version": version, "file": final.name, "sha256": sha256_file(final)}
            self._save(d)
        if old and Path(old["file"]).name != final.name:
            (final.parent / Path(old["file"]).name).unlink(missing_ok=True)
        return {"size": size, "version": version, "estimated_s_per_photo": round(est, 2), "available": size in self.detector.models}

    def status(self, hold=False):
        """hold: the window cannot show a question now (a lamp alert is waiting for its answer, a report is being written): the count-down does not run."""
        with self.lock:
            question = None
            if self.ask:
                now = time.monotonic()
                if hold:
                    self.ask.update(deadline=now + APPROVE_S, seen=False)
                else:
                    if not self.ask["seen"]:
                        self.ask.update(deadline=now + APPROVE_S, seen=True)
                    cmd = self.ask["cmd"]
                    question = {"action": cmd.get("action"), "orders": self._orders(cmd), "seconds_left": max(0, round(self.ask["deadline"] - now))}
        d = _load(self.settings.data_dir)
        if d["session"] and not self.busy() and not self.ask and time.monotonic() - self.ended > NEXT_WAIT_S:   # the next order does not come (server unreachable): do not keep the operator waiting
            self.no_order()
            d = _load(self.settings.data_dir)
        active = bool(d["session"])
        p = self.progress if active else None
        return {"active": active, "action": d["session"]["action"] if active else None, "progress": dict(p) if p else None, "notice": d["notice"], "question": question}

    def seen(self, notice_id):
        with self.lock:
            d = _load(self.settings.data_dir)
            if d["notice"] and d["notice"]["id"] == notice_id:
                d["notice"] = None
                self._save(d)
