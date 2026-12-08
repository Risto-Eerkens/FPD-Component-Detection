"""Trainings launched from the Training page: job records, launcher (one at a time), schedule"""
import csv
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import psutil
except ImportError:   # pragma: no cover - psutil is in requirements.txt
    psutil = None

from fada_server import training_plan as plan
from fada_server.procs import stop_tree

OPEN = ("scheduled", "running")
LOOK_BACK = 500            # jobs the watcher looks at (a cross-validation adds one job per display)
EXPIRE_HOURS = 24          # a scheduled training that cannot start within this time after its time is dropped
KILL_AFTER_S = 15          # after SIGTERM, SIGKILL
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
FLAGS = {"epochs", "imgsz", "batch", "seed", "degrees", "copy_paste", "mosaic", "close_mosaic", "scale", "translate", "flipud", "fliplr", "erasing", "mixup", "cutmix", "hsv_h", "hsv_s", "hsv_v",
         "shear", "perspective", "noise_p", "flare_p", "shadow_p", "fog_p"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, size TEXT NOT NULL, params TEXT NOT NULL, form TEXT NOT NULL, scheduled_for TEXT);
CREATE TABLE IF NOT EXISTS job_events(id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL, ts TEXT NOT NULL, status TEXT NOT NULL, detail TEXT);
CREATE TRIGGER IF NOT EXISTS jobs_no_update BEFORE UPDATE ON jobs BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS jobs_no_delete BEFORE DELETE ON jobs BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS jevents_no_update BEFORE UPDATE ON job_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS jevents_no_delete BEFORE DELETE ON job_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
"""


def _now():
    return datetime.now(timezone.utc)


def _iso(d):
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


class JobStore:
    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        with self._c() as c:
            c.executescript(SCHEMA)

    def _c(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def create(self, user, size, params, form, scheduled_for, status=None):
        with self.lock, self._c() as c:
            jid = c.execute("INSERT INTO jobs(ts, username, size, params, form, scheduled_for) VALUES(?,?,?,?,?,?)", (_iso(_now()), user, size, json.dumps(params), json.dumps(form), scheduled_for)).lastrowid
            c.execute("INSERT INTO job_events(job_id, ts, status, detail) VALUES(?,?,?,?)", (jid, _iso(_now()), status or ("scheduled" if scheduled_for else "queued"), ""))
        return jid

    def event(self, jid, status, detail=""):
        with self.lock, self._c() as c:
            c.execute("INSERT INTO job_events(job_id, ts, status, detail) VALUES(?,?,?,?)", (jid, _iso(_now()), status, detail if isinstance(detail, str) else json.dumps(detail)))

    def jobs(self, limit=20):
        with self._c() as c:
            rows = c.execute("SELECT j.*, (SELECT status FROM job_events e WHERE e.job_id = j.id ORDER BY e.id DESC LIMIT 1) AS status, "
                             "(SELECT detail FROM job_events e WHERE e.job_id = j.id ORDER BY e.id DESC LIMIT 1) AS detail, "
                             "(SELECT ts FROM job_events e WHERE e.job_id = j.id AND e.status = 'running' ORDER BY e.id LIMIT 1) AS started, "
                             "(SELECT ts FROM job_events e WHERE e.job_id = j.id ORDER BY e.id DESC LIMIT 1) AS last_ts, "
                             "(SELECT detail FROM job_events e WHERE e.job_id = j.id AND e.status = 'running' ORDER BY e.id LIMIT 1) AS run_detail "
                             "FROM jobs j ORDER BY j.id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["params"], d["form"] = json.loads(d["params"]), json.loads(d["form"])
            d["run"] = json.loads(d["run_detail"]) if d.get("run_detail") else {}
            out.append(d)
        return out

    def get(self, jid):
        return next((j for j in self.jobs(10 ** 6) if j["id"] == jid), None)

    def cv_jobs(self, group):
        """The fold trainings of one cross-validation, first fold first."""
        return sorted((j for j in self.jobs(10 ** 6) if j["form"].get("cv_group") == group), key=lambda j: j["id"])


def gpu_used_mib(gpu_id=None):
    """Memory in use right now (MiB) on this GPU (id = its UUID) or on the first one, by anything; None when it cannot be read."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"] + (["-i", gpu_id] if gpu_id and gpu_id.startswith("GPU-") else [])
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.split()
        return int(float(out[0])) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def fold_result(results_csv, log_text=None, classes=()):
    """Numbers of one finished fold: {"epochs", "saved", "saved_epoch", "last"} of the MASK mAP50, or None without results"""
    try:
        with open(results_csv, newline="") as f:
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
        m = [float(r["metrics/mAP50(M)"]) for r in rows]
        fit = [float(r["metrics/mAP50-95(M)"]) + float(r.get("metrics/mAP50-95(B)") or 0) for r in rows]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not m:
        return None
    best = fit.index(max(fit))
    saved = m[best]
    if log_text:
        from .training_page import parse_train_log   # imported here: training_page imports this module
        lines = log_text.split("\n")
        if any(ln.strip().startswith("Validating ") for ln in lines):
            info, _err = parse_train_log(log_text, list(classes))
            if info:
                saved = info["map50"]
    return {"epochs": len(m), "saved": round(saved, 4), "saved_epoch": best + 1, "last": round(m[-1], 4)}


CV_DONE = re.compile(r"saved ([0-9.]+) \(epoch (\d+)\), last ([0-9.]+)")


def cv_summary(group_jobs):
    """What the page shows of one cross-validation: its folds, the state and the means of the finished folds."""
    folds = []
    for j in group_jobs:
        m = CV_DONE.search(j.get("detail") or "") if j["status"] == "finished" else None
        folds.append({"job": j["id"], "display": j["form"].get("cv_fold", "?"), "status": j["status"], "detail": j.get("detail") or "", "train": j["run"].get("train"), "val": j["run"].get("val"),
                      "saved": float(m.group(1)) if m else None, "saved_epoch": int(m.group(2)) if m else None, "last": float(m.group(3)) if m else None,
                      "epochs": int((j.get("detail") or "0").split()[0]) if m else None})
    states = [f["status"] for f in folds]
    done = [f for f in folds if f["saved"] is not None]
    if any(s in ("running", "queued", "scheduled") for s in states):
        state = "running" if any(s in ("running", "finished") for s in states) else ("scheduled" if group_jobs[0]["scheduled_for"] else "waiting")
    elif "failed" in states:
        state = "failed"
    elif "cancelled" in states:
        state = "cancelled"
    else:
        state = "finished"
    first = group_jobs[0]
    return {"id": first["id"], "group": first["form"]["cv_group"], "size": first["size"], "ts": first["ts"].replace("T", " ").rstrip("Z")[:16], "user": first["username"], "params": first["params"], "folds": folds, "state": state,
            "total": len(folds), "expected": int(first["form"].get("cv_n") or len(folds)), "done": len(done),
            "current": next((f["display"] for f in folds if f["status"] == "running"), ""),
            "mean_saved": sum(f["saved"] for f in done) / len(done) if done else None, "mean_last": sum(f["last"] for f in done) / len(done) if done else None,
            "when": (first["scheduled_for"] or "").replace("T", " ").rstrip("Z")[:16]}


def log_tail(path, lines=12):
    """The last lines of the training log without colour codes and progress-bar redraws."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            txt = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    txt = ANSI.sub("", txt).replace("\r", "\n")
    return [ln.strip()[:200] for ln in txt.split("\n") if ln.strip()][-lines:]


def log_view(path, lines=300):
    """The end of the training log as a terminal would show it"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 120000))
            txt = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    out = []
    for raw in ANSI.sub("", txt).split("\n"):
        seg = [s for s in raw.split("\r") if s.strip()]
        if seg:
            out.append(seg[-1].rstrip()[:260])
    return out[-lines:]


def read_results(path):
    """[(epoch, seconds, mask mAP50, mask mAP50-95)] of results.csv (names of the columns, not positions)."""
    out = []
    try:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                r = {k.strip(): v for k, v in r.items()}
                out.append((int(float(r["epoch"])), float(r["time"]), float(r.get("metrics/mAP50(M)") or 0), float(r.get("metrics/mAP50-95(M)") or 0)))
    except (OSError, ValueError, KeyError):
        pass
    return out


class Trainer:
    def __init__(self, settings, store, jobs, cfg, gpu_info, tflops_label=None, watch=True):
        self.settings, self.store, self.jobs, self.cfg, self.gpu_info = settings, store, jobs, cfg, gpu_info
        self.pipe = (plan.SERVER_DIR / (cfg.get("pipeline_dir") or "..")).resolve()
        self.script = self.pipe / (cfg.get("train_script") or "train.py")
        self.busy_mib = int(cfg.get("gpu_busy_mib") or 1500)
        self.fp32 = cfg.get("amp") is False   # config.yaml admin.training.amp: false -> every training in fp32
        self.procs, self.cancelled, self.lock = {}, {}, threading.RLock()
        self.blockers = []   # functions that return a reason
        self.dir = settings.data_dir / "training_jobs"
        if watch:
            threading.Thread(target=self._loop, daemon=True, name="training-watch").start()

    @property
    def dataset(self):   # the base dataset in use now: imported in Edit profile, set in config.yaml, or None
        return plan.base_paths(self.settings, self.cfg)[0]

    def _loop(self):
        while True:
            try:
                self.poll()
            except Exception:   # noqa: BLE001 - the watcher must never die
                pass
            time.sleep(5)

    # ---- paths of a job ----
    def tag(self, jid):
        return f"srv{jid}"

    def run_dir(self, jid, size):
        return self.pipe / "runs" / f"yolo26{size}-seg_{self.tag(jid)}" / self.tag(jid)

    def running(self):
        return next((j for j in self.jobs.jobs(LOOK_BACK) if j["status"] == "running"), None)

    def cv_open(self):
        """True while a cross-validation has a fold running or waiting."""
        return any(j["form"].get("cv_group") and j["status"] in ("running", "queued", "scheduled") for j in self.jobs.jobs(LOOK_BACK))

    # ---- checks and launch ----
    def can_start(self, gpu_id=None):
        """'' when a training may start now, else the reason."""
        for blocker in self.blockers:
            why = blocker()
            if why:
                return why
        if gpu_id and gpu_id == self.store.sam_gpu()[0]:
            return "This GPU is reserved for SAM (CVAT)."
        for j in self.jobs.jobs(LOOK_BACK):   # one training per GPU: another GPU may train another one at the same time
            if j["status"] == "running" and (j["run"].get("gpu_id") or None) == (gpu_id or None):
                return "Another training is running on this GPU." if gpu_id and str(gpu_id).startswith("GPU-") else "Another training is running."
        used = gpu_used_mib(gpu_id)
        if used is not None and used > self.busy_mib:
            return f"The GPU is in use by another program ({used / 1024:.1f} GB)."
        return ""

    def _weights(self, size):
        w = self.pipe / f"yolo26{size}-seg.pt"
        if not w.exists():   # the public starting weights of Ultralytics: fetched once, the first time they are needed
            try:
                from ultralytics.utils.downloads import attempt_download_asset
                attempt_download_asset(str(w))
            except Exception:   # noqa: BLE001 - no internet: the training fails with the message below
                pass
        return w if w.exists() else None

    def fold_files(self, form):
        """The photos a training with this form would use: ({"train", "validation", "roles", "val_displays"}, error)."""
        pl = plan.build_plan(self.settings, self.store, self.cfg, {**form, "plan": "1"})
        if pl["problems"]:
            return None, " ".join(pl["problems"][:2])
        files = {"train": [], "validation": []}
        dataset = self.dataset
        for role, items in pl["files"].items():
            if role in files:
                for kind, name in items:
                    p = (dataset / "images" / "train" / name) if kind == "base" else (self.settings.data_dir / "training_pool" / "images" / name)
                    if p.exists():
                        files[role].append(str(p))
        if not files["train"] or not files["validation"]:
            return None, "The plan has no training or no validation photo that exists on this server."
        return {**files, "roles": {r["display"]: r["role"] for r in pl["rows"]}, "val_displays": sorted(r["display"] for r in pl["rows"] if r["role"] == "validation")}, ""

    def build_fold(self, jid, form):
        """Writes folds/srv<id>/{data.yaml, train.txt, val.txt}: the monitors of the plan, or the lists frozen when a cross-validation was created"""
        files = form.get("frozen")
        if files:
            gone = [p for p in files["train"] + files["validation"] if not Path(p).exists()]
            if gone:
                return None, f"{len(gone)} photo(s) of this cross-validation are no longer on this server (first: {Path(gone[0]).name})."
        else:
            files, err = self.fold_files(form)
            if err:
                return None, err
        fold = self.pipe / "folds" / self.tag(jid)
        fold.mkdir(parents=True, exist_ok=True)
        (fold / "train.txt").write_text("\n".join(files["train"]) + "\n")
        (fold / "val.txt").write_text("\n".join(files["validation"]) + "\n")
        names = "\n".join(f"  {i}: {n}" for i, n in enumerate(self.settings.classes))
        (fold / "data.yaml").write_text(f"path: {fold}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n")
        return {"train": len(files["train"]), "val": len(files["validation"]), "roles": files["roles"], "val_displays": files["val_displays"]}, ""

    def create_cv(self, user, size, params, folds, keep, scheduled_for):
        """Creates the fold trainings of one cross-validation"""
        with self.lock:
            forms = []
            for f in folds:
                form = {**keep, **{k: v for k, v in f["form"].items() if k.startswith("role_")}, "cv_fold": f["display"], "cv_n": len(folds)}
                files, err = self.fold_files(form)
                if err:
                    return [], f"{f['display']}: {err}"
                forms.append({**form, "frozen": files})
            group = secrets.token_hex(6)
            return [self.jobs.create(user, size, params, {**form, "cv_group": group}, scheduled_for, status="queued") for form in forms], ""

    def retry(self, user, jid):
        """Starts again a training that failed or was cancelled, as a NEW one with the same model, parameters and data (a cross-validation: all its folds)"""
        with self.lock:
            job = self.jobs.get(jid)
            if job is None:
                return [], "Unknown training."
            group = job["form"].get("cv_group")
            members = self.jobs.cv_jobs(group) if group else [job]
            if any(m["status"] in ("running", "queued", "scheduled") for m in members):
                return [], "It is still running or waiting."
            if not any(m["status"] in ("failed", "cancelled") for m in members):
                return [], "Only a training that failed or was cancelled can be tried again."
            if not group:
                form = {k: v for k, v in job["form"].items() if k != "frozen"}
                return [self.jobs.create(user, job["size"], job["params"], form, None, status="queued")], ""
            forms = []
            for m in members:
                form = {k: v for k, v in m["form"].items() if k not in ("frozen", "cv_group")}
                files, err = self.fold_files(form)
                if err:
                    return [], f"{form.get('cv_fold')}: {err}"
                forms.append({**form, "frozen": files})
            new = secrets.token_hex(6)
            return [self.jobs.create(user, members[0]["size"], members[0]["params"], {**f, "cv_group": new}, None, status="queued") for f in forms], ""

    def cv_active(self):
        """True while a cross-validation has a fold running, or waiting for the GPU (not one scheduled for later)."""
        now = _iso(_now())
        return any(j["form"].get("cv_group") and (j["status"] == "running" or (j["status"] == "queued" and (j["scheduled_for"] or "") <= now)) for j in self.jobs.jobs(LOOK_BACK))

    def _stop_cv(self, group, why):
        """Every fold of the cross-validation that has not started is cancelled."""
        for j in self.jobs.cv_jobs(group):
            if j["status"] in ("queued", "scheduled"):
                self.jobs.event(j["id"], "cancelled", why)

    def precision(self, gpu_name):
        """The precision a training of this page uses on this card."""
        return "fp32" if self.fp32 or re.search(r"GTX (10|16)\d\d", gpu_name or "") else "amp"

    def command(self, jid, size, params, gpu_name):
        cmd = [sys.executable, str(self.script), "--fold", self.tag(jid), "--model", f"yolo26{size}-seg.pt", "--tag", self.tag(jid)]
        for k in sorted(FLAGS & set(params)):
            cmd += ["--" + k.replace("_", "-"), str(params[k])]
        if self.precision(gpu_name) == "fp32":
            cmd.append("--no-amp")   # chosen in config.yaml, or fp16 gives NaN on these cards (seen on the GTX 1650)
        return cmd

    def launch(self, jid):
        """Starts job `jid` now. Returns '' or the reason it could not start (the job is then marked failed)."""
        with self.lock:
            job = self.jobs.get(jid)
            if job is None or job["status"] not in ("queued", "scheduled"):
                return "This training cannot be started."
            gpu = self.gpu_info(job["form"].get("gpu"))
            why = self.can_start(gpu.get("id"))
            if why:
                return why
            def fail(m):
                self.jobs.event(jid, "failed", m)
                if job["form"].get("cv_group"):
                    self._stop_cv(job["form"]["cv_group"], f"the cross-validation stopped: fold {job['form'].get('cv_fold')} failed")
                return m
            if not self.script.exists():
                return fail(f"train.py not found at {self.script}.")
            if self._weights(job["size"]) is None:
                return fail(f"The starting weights yolo26{job['size']}-seg.pt are not in {self.pipe} and could not be downloaded.")
            counts, err = self.build_fold(jid, job["form"])
            if err:
                return fail(err)
            d = self.dir / str(jid)
            d.mkdir(parents=True, exist_ok=True)
            cmd = self.command(jid, job["size"], job["params"], gpu.get("name"))
            try:
                env = {**os.environ, "PYTHONUTF8": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"} | ({"CUDA_VISIBLE_DEVICES": gpu["id"]} if str(gpu.get("id", "")).startswith("GPU-") else {})   # the GPU chosen on the page
                proc = subprocess.Popen(cmd, cwd=self.pipe, env=env, stdout=open(d / "log.txt", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                return fail(f"Could not start the training: {e}")
            self.procs[jid] = proc
            ctime = psutil.Process(proc.pid).create_time() if psutil else 0
            self.store.add_use(counts["roles"], f"training job {jid}")   # the monitors have now been seen: never Test again
            self.jobs.event(jid, "running", {"pid": proc.pid, "ctime": ctime, "gpu": gpu.get("name"), "gpu_id": gpu.get("id"), "tflops": gpu.get("tflops"), "train": counts["train"], "val": counts["val"],
                                              "val_displays": counts["val_displays"], "cmd": " ".join(cmd[2:])})
            return ""

    def cancel(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            group = job["form"].get("cv_group") if job else None
            if group:
                members = self.jobs.cv_jobs(group)
                if not any(m["status"] in OPEN + ("queued",) for m in members):
                    return "This cross-validation is not waiting or running."
                self._stop_cv(group, "the cross-validation was cancelled")
                running = next((m for m in members if m["status"] == "running"), None)
                if running:
                    self.cancelled[running["id"]] = time.time()
                    self._signal(running)
                return ""
            if job is None or job["status"] not in OPEN + ("queued",):
                return "This training is not waiting or running."
            if job["status"] == "running":
                self.cancelled[jid] = time.time()
                self._signal(job)
                return ""
            self.jobs.event(jid, "cancelled", "cancelled before it started")
            return ""

    def _alive(self, job):
        pid, ctime = job["run"].get("pid"), job["run"].get("ctime")
        proc = self.procs.get(job["id"])
        if proc is not None:
            return proc.poll() is None
        if not pid or psutil is None:
            return False
        try:
            p = psutil.Process(pid)
            return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and (not ctime or abs(p.create_time() - ctime) < 2)
        except psutil.Error:
            return False

    def _signal(self, job, force=False):
        """By PID of the process the training was started as, with its children (never by name)."""
        pid = job["run"].get("pid")
        if pid:
            stop_tree(pid, force, job["run"].get("ctime"))

    # ---- watcher ----
    def poll(self):
        with self.lock:
            now = _now()
            for job in self.jobs.jobs(LOOK_BACK):
                if job["status"] == "running":
                    if self._alive(job):
                        if job["id"] in self.cancelled and time.time() - self.cancelled[job["id"]] > KILL_AFTER_S:
                            self._signal(job, force=True)
                        continue
                    self._finish(job)
                elif job["status"] == "scheduled" and job["scheduled_for"] and _parse(job["scheduled_for"]) <= now:
                    if now - _parse(job["scheduled_for"]) > timedelta(hours=EXPIRE_HOURS):
                        self.jobs.event(job["id"], "failed", "missed: it could not start within 24 hours of its time")
                    else:
                        self.launch(job["id"])   # when something blocks it, it stays scheduled and is tried again
            self._next_folds(now)

    def _next_folds(self, now):
        """Starts the next waiting fold of each cross-validation, first fold first, once the one before it has finished"""
        groups = {j["form"]["cv_group"] for j in self.jobs.jobs(LOOK_BACK) if j["form"].get("cv_group") and j["status"] == "queued"}
        ahead = False   # an earlier cross-validation is running or waits for the GPU
        for group in sorted(groups, key=lambda g: self.jobs.cv_jobs(g)[0]["id"]):
            folds = self.jobs.cv_jobs(group)
            if any(j["status"] == "running" for j in folds):
                ahead = True
                continue
            bad = next((j for j in folds if j["status"] in ("failed", "cancelled")), None)
            if bad:
                self._stop_cv(group, f"the cross-validation stopped: fold {bad['form'].get('cv_fold')} {bad['status']}")
                continue
            nxt = next(j for j in folds if j["status"] == "queued")
            if nxt["scheduled_for"] and nxt["id"] == folds[0]["id"]:
                at = _parse(nxt["scheduled_for"])
                if at > now:
                    continue
                if now - at > timedelta(hours=EXPIRE_HOURS):
                    self.jobs.event(nxt["id"], "failed", "missed: it could not start within 24 hours of its time")
                    self._stop_cv(group, "the cross-validation could not start within 24 hours of its time")
                    continue
            if ahead:   # its time has come, but an earlier cross-validation goes first
                continue
            self.launch(nxt["id"])
            ahead = True   # a later cross-validation never overtakes this one, even when it could not start yet

    def _finish(self, job):
        jid, size = job["id"], job["size"]
        rc = self.procs.pop(jid, None)
        rc = rc.returncode if rc is not None else None
        res = read_results(self.run_dir(jid, size) / "results.csv")
        best = self.run_dir(jid, size) / "weights" / "best.pt"
        group = job["form"].get("cv_group")
        if jid in self.cancelled:
            self.cancelled.pop(jid, None)
            self.jobs.event(jid, "cancelled", f"stopped by the administrator after {len(res)} epochs")
            return
        if not res or not best.exists() or (rc not in (0, None)):
            tail = log_tail(self.dir / str(jid) / "log.txt", 2)
            self.jobs.event(jid, "failed", (f"exit code {rc}. " if rc not in (0, None) else "") + (" | ".join(tail) if tail else "no results were written"))
            if group:
                self._stop_cv(group, f"the cross-validation stopped: fold {job['form'].get('cv_fold')} failed")
            return
        fold = None
        if group:   # a fold of a cross-validation is a measurement, not a model
            try:
                text = ANSI.sub("", (self.dir / str(jid) / "log.txt").read_text(encoding="utf-8", errors="replace")).replace("\r", "\n")
            except OSError:
                text = None
            # a training killed half way
            complete = len(res) >= int(job["params"].get("epochs", 0)) or bool(text and ("EarlyStopping" in text or "epochs completed in" in text))
            fold = fold_result(self.run_dir(jid, size) / "results.csv", text, self.settings.classes) if complete else None
            if fold is None:
                why = "the results of this fold could not be read" if complete else f"interrupted after {len(res)} of {job['params'].get('epochs')} epochs (was the server restarted?)"
                self.jobs.event(jid, "failed", why)
                self._stop_cv(group, f"the cross-validation stopped: fold {job['form'].get('cv_fold')} failed")
                return
            self._add_speed(job, res)
        else:
            self._register(job, res, best)
        try:   # the new photos of the review that this training used become data of their display
            pl = plan.build_plan(self.settings, self.store, self.cfg, {**job["form"], "plan": "1"})
            used = [Path(n).stem for role in ("train", "validation", "test") for kind, n in pl["files"][role] if kind == "pool"]
            if group:   # exactly the frozen lists
                pool = (self.settings.data_dir / "training_pool" / "images").resolve()
                used = [Path(p).stem for role in ("train", "validation") for p in job["form"]["frozen"][role] if Path(p).resolve().parent == pool]
            self.store.mark_trained(used, jid)
        except sqlite3.Error:
            pass
        if fold:
            self.jobs.event(jid, "finished", f"{fold['epochs']} epochs, mask mAP50 saved {fold['saved']:.4f} (epoch {fold['saved_epoch']}), last {fold['last']:.4f}")
        else:
            self.jobs.event(jid, "finished", f"{len(res)} epochs, best mask mAP50 {max(r[2] for r in res):.3f}")

    def _register(self, job, res, best):
        """The finished training becomes a run on the Models page (lamp recall still to be measured) and adds its speed to the time estimates."""
        import hashlib
        import secrets
        jid, size, run = job["id"], job["size"], job["run"]
        folder = "training_runs/" + secrets.token_hex(8)
        d = self.settings.data_dir / folder
        d.mkdir(parents=True, exist_ok=True)
        data = best.read_bytes()
        (d / "best.pt").write_bytes(data)
        val = "+".join(run.get("val_displays") or []) or "validation"
        params = {k: v for k, v in job["params"].items()} | {"model": f"yolo26{size}-seg.pt"}
        self.store.add_run(job["username"], size, f"server job {jid}", val, params, {"map50": max(r[2] for r in res), "lamp_recall": None, "lamp_fp": None, "map50_95": max(r[3] for r in res)}, [],
                           f"trained on this server (job {jid}); lamp recall not measured yet", folder + "/best.pt", hashlib.sha256(data).hexdigest(), len(data))
        self._add_speed(job, res)

    def _add_speed(self, job, res):
        jid, size, run = job["id"], job["size"], job["run"]
        if run.get("tflops") and res and run.get("train"):
            p = job["params"]
            self.store.add_speed(run.get("gpu") or "server GPU", float(run["tflops"]), size, int(run["train"]), round(res[-1][1] / len(res), 1), f"server job {jid}", int(run.get("val") or 0),
                                 precision="fp32" if "--no-amp" in (run.get("cmd") or "") else "amp", batch=p.get("batch"), imgsz=p.get("imgsz", 640),
                                 effects=sum(p.get(k, 0) for k in ("noise_p", "flare_p", "shadow_p", "fog_p")))

    # ---- what the page shows ----
    def progress(self, job):
        """For a running job: epoch, total, elapsed, remaining (from the measured pace) and the end of the log."""
        res = read_results(self.run_dir(job["id"], job["size"]) / "results.csv")
        total = int(job["params"].get("epochs", 0))
        started = _parse(job["started"]) if job.get("started") else _now()
        elapsed = (_now() - started).total_seconds()
        per = res[-1][1] / len(res) if res else None
        return {"epoch": len(res), "total": total, "elapsed": elapsed, "remaining": per * (total - len(res)) if per else None, "map50": max((r[2] for r in res), default=None),
                "log": log_tail(self.dir / str(job["id"]) / "log.txt"), "cancelling": job["id"] in self.cancelled}
