"""'Training' and 'Models' pages of the admin site"""
import csv
import hashlib
import hmac
import io
import json
import re
import secrets
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import zipfile

import yaml
from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from fada_server.dashboard import _query, top_models
from fada_server.roles import is_root
from fada_server import hw_estimate
from fada_server import training_jobs
from fada_server import training_plan as plan
from fada_server import sam_install
from fada_server import cvat_setup
from fada_server import base_import
from fada_common.modelsync import MODEL_FILE, VERSION_RE, ModelStore, sha256_file

SIZES = {"s": "yolo26s-seg", "x": "yolo26x-seg"}
# The recipe we recommend (the recipe of the V5 cross-validation)
RECIPE = {"epochs": 100, "imgsz": 640, "batch": 2, "seed": 0, "degrees": 45, "flipud": 0.5, "fliplr": 0.5, "scale": 0.5, "translate": 0.1, "shear": 0.0, "perspective": 0.0, "mosaic": 1.0,
          "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.5, "erasing": 0.4, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4}
PARAM_KEYS = list(RECIPE) + ["model", "patience", "workers", "amp", "optimizer", "lr0"]
MAX_UPLOAD_MB = 800
# Minimum GPU memory to train
MIN_VRAM_GIB = {"s": 2.7, "x": 7.4}
MIN_VRAM_NOMINAL = {"s": 3, "x": 8}
# Memory of a training by batch size, in GiB
BATCH_COST = {"s": (0.30, 0.68), "x": (1.0, 0.75)}
SAFETY = 1.2
CONTEXT_GIB = 0.4
MIN_BATCH = {"s": 1, "x": 2}   # model x is not trained with a batch of 1


CARD_GB = (2, 3, 4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 40, 48, 80)   # memory sizes of graphics cards (nominal GB)


def _per_photo(size, imgsz):
    """Memory per photo grows with the number of pixels (an assumption: measured only at 640)."""
    return BATCH_COST[size][1] * (imgsz / 640) ** 2


def needed_gb(size, batch, imgsz=640):
    """The smallest common card (nominal GB) expected to run `batch` photos at a time: the inverse of max_batch."""
    need = (BATCH_COST[size][0] + _per_photo(size, imgsz) * batch) * SAFETY + CONTEXT_GIB
    return max(MIN_VRAM_NOMINAL[size], next((g for g in CARD_GB if g * 0.92 >= need), CARD_GB[-1]))


def max_batch(size, gib, imgsz=640):
    """The largest batch size that is expected to fit in `gib` GiB of GPU memory (0 = not even batch 1)."""
    return max(0, int(((gib - CONTEXT_GIB) / SAFETY - BATCH_COST[size][0]) / _per_photo(size, imgsz) + 1e-6))


TFLOPS = {"GTX 1650": 2.98, "GTX 1660": 5.0, "RTX 2060": 6.5, "RTX 3050": 9.1, "RTX 3060": 12.7, "RTX 3070": 20.3, "RTX 3080": 29.8, "RTX 3090": 35.6,
          "RTX 4060": 15.1, "RTX 4060 TI": 22.1, "RTX 4070": 29.1, "RTX 4070 TI": 40.1, "RTX 4080": 48.7, "RTX 4090": 82.6}
# Seconds per epoch measured on the 5-fold runs of the V4 dataset
FOLDS = ((156, 136), (258, 34), (259, 33), (226, 66), (269, 23))   # (training, validation) photos of D1v4, D2v4, D4v4, D5v4, D6v4
REFERENCE = [("GTX 1650", 2.98, "s", n, v, s) for (n, v), s in zip(FOLDS, (38.9, 51.7, 51.5, 41.1, 46.5))] + \
            [("RTX 4070", 29.1, "x", n, v, s) for (n, v), s in zip(FOLDS + ((292, 23),), (18.8, 22.7, 22.3, 21.7, 22.7, 24.7))]
# Seconds per epoch measured on the 7-fold cross-validations of the V5 dataset
_V5 = ((262, 136), (364, 34), (360, 38), (365, 33), (332, 66), (365, 33), (363, 35))   # D1 D2 D3 D4 D5 D8 D9
MEASURED = [("RTX 4070", 29.1, "s", n, v, s, "fp32", 2) for (n, v), s in zip(_V5, (14.2, 17.1, 16.8, 17.0, 16.2, 17.2, 17.2))] + \
           [("RTX 4070", 29.1, "x", n, v, s, "amp", 4) for (n, v), s in zip(_V5, (26.9, 30.0, 31.2, 29.9, 29.0, 29.7, 31.7))]
MEASURED_SOURCE = "measured, V5 cross-validations"
RECENT_POINTS = 10     # the newest measurements used for an estimate
CROSS_GPU = 0.6        # from one GPU to another the time per epoch follows
VAL_WEIGHT = 0.35   # a validation photo costs about this much of a training photo in an epoch
EFFECTS_COST = 0.6  # each unit of the summed probabilities of the camera effects
# Share of the epochs that runs before early stopping
EARLY_STOP_SHARE = {"s": 0.66, "x": 0.57}
TEXT_RE = re.compile(r"^[A-Za-z0-9 ._:/()+,-]{0,60}$")
REASON_RE = re.compile(r"^[\w .,:;()/+\-'!?%]{5,200}$")   # why a model was approved without the gates
_lock = threading.Lock()


def gpu_key(name):
    """'NVIDIA GeForce RTX 4070' and 'RTX 4070' are the same card."""
    return " ".join((name or "").upper().replace("NVIDIA", "").replace("GEFORCE", "").replace("GPU", "").split())


def point_precision(p):
    """"fp32" or "amp" of a stored measurement; the old ones did not store it: the GTX 10/16 cards train in fp32, the others used AMP."""
    return p.get("precision") or ("fp32" if re.search(r"GTX (10|16)\d\d", gpu_key(p.get("gpu"))) else "amp")


def time_text(est):
    """'2 h 10 min to 3 h 15 min', or one value when both ends round to the same."""
    return f"about {est['low']}" if est["low"] == est["high"] else f"{est['low']} to {est['high']}"


class TrainingStore:
    def __init__(self, path):
        self.path = Path(path)
        with self._c() as c:
            c.executescript("CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, size TEXT NOT NULL, tag TEXT, val_set TEXT, params TEXT, metrics TEXT, per_class TEXT,"
                            " weights TEXT, sha256 TEXT, bytes INTEGER, note TEXT);"
                            "CREATE TABLE IF NOT EXISTS approvals(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL, ts TEXT NOT NULL, username TEXT, version TEXT NOT NULL);"
                            "CREATE TABLE IF NOT EXISTS speed(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, gpu TEXT, tflops REAL NOT NULL, size TEXT NOT NULL, photos INTEGER NOT NULL, sec_epoch REAL NOT NULL, source TEXT, val_photos INTEGER NOT NULL DEFAULT 0);"
                            "CREATE TABLE IF NOT EXISTS display_use(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, display TEXT NOT NULL, role TEXT NOT NULL, source TEXT);"
                            "CREATE TABLE IF NOT EXISTS pool_added(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, photo TEXT NOT NULL, action TEXT NOT NULL);"
                            "CREATE TABLE IF NOT EXISTS plan_roles(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, display TEXT NOT NULL, role TEXT NOT NULL);"
                            "CREATE TRIGGER IF NOT EXISTS proles_no_update BEFORE UPDATE ON plan_roles BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS proles_no_delete BEFORE DELETE ON plan_roles BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TABLE IF NOT EXISTS pool_trained(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, photo TEXT NOT NULL, job_id INTEGER NOT NULL);"
                            "CREATE TRIGGER IF NOT EXISTS ptr_no_update BEFORE UPDATE ON pool_trained BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS ptr_no_delete BEFORE DELETE ON pool_trained BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS padd_no_update BEFORE UPDATE ON pool_added BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS padd_no_delete BEFORE DELETE ON pool_added BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS use_no_update BEFORE UPDATE ON display_use BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS use_no_delete BEFORE DELETE ON display_use BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS speed_no_update BEFORE UPDATE ON speed BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS speed_no_delete BEFORE DELETE ON speed BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS runs_no_update BEFORE UPDATE ON runs BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON runs BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS appr_no_update BEFORE UPDATE ON approvals BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS appr_no_delete BEFORE DELETE ON approvals BEGIN SELECT RAISE(ABORT, 'append-only'); END;")
            c.executescript("CREATE TABLE IF NOT EXISTS deleted_models(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, version TEXT NOT NULL, run_id INTEGER, bytes INTEGER, sha256 TEXT);"
                            "CREATE TRIGGER IF NOT EXISTS delm_no_update BEFORE UPDATE ON deleted_models BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS delm_no_delete BEFORE DELETE ON deleted_models BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TABLE IF NOT EXISTS sam_gpu(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, gpu_id TEXT NOT NULL, gpu_name TEXT);"
                            "CREATE TRIGGER IF NOT EXISTS samg_no_update BEFORE UPDATE ON sam_gpu BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS samg_no_delete BEFORE DELETE ON sam_gpu BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TABLE IF NOT EXISTS sam_model(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, model TEXT NOT NULL);"
                            "CREATE TRIGGER IF NOT EXISTS samm_no_update BEFORE UPDATE ON sam_model BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS samm_no_delete BEFORE DELETE ON sam_model BEGIN SELECT RAISE(ABORT, 'append-only'); END;")
        self._migrate()

    def set_sam_gpu(self, user, gpu_id, name=""):
        """The GPU reserved for SAM (CVAT); '' = SAM on the CPU, nothing reserved. The latest row counts."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.execute("INSERT INTO sam_gpu(ts, username, gpu_id, gpu_name) VALUES(?,?,?,?)", (ts, user, gpu_id or "", name or ""))

    def set_sam_model(self, user, model):
        """The SAM model (b, l or h) is chosen ONCE: after the first row it cannot be changed."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            if c.execute("SELECT 1 FROM sam_model LIMIT 1").fetchone():
                raise ValueError("The SAM model was already chosen.")
            c.execute("INSERT INTO sam_model(ts, username, model) VALUES(?,?,?)", (ts, user, model))

    def reset_sam(self):
        """FOR THE DEVELOPER only (tools/sam_reset.py, never reachable from the site): forget the SAM hardware and model so they can be chosen again."""
        with _lock, self._c() as c:
            c.executescript("DROP TRIGGER IF EXISTS samg_no_delete; DROP TRIGGER IF EXISTS samm_no_delete; DELETE FROM sam_gpu; DELETE FROM sam_model;"
                            "CREATE TRIGGER IF NOT EXISTS samg_no_delete BEFORE DELETE ON sam_gpu BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS samm_no_delete BEFORE DELETE ON sam_model BEGIN SELECT RAISE(ABORT, 'append-only'); END;")

    def sam_model(self):
        """(model, when) or ('', '')."""
        with self._c() as c:
            r = c.execute("SELECT model, ts FROM sam_model ORDER BY id LIMIT 1").fetchone()
        return (r[0], r[1].replace("T", " ").rstrip("Z")[:16]) if r else ("", "")

    def sam_gpu(self):
        """(gpu id, gpu name) reserved for SAM, or ('', '')."""
        with self._c() as c:
            r = c.execute("SELECT gpu_id, gpu_name FROM sam_gpu ORDER BY id DESC LIMIT 1").fetchone()
        return (r[0], r[1] or "") if r else ("", "")

    def add_deleted(self, user, version, run_id, size, sha):
        """The weights of a model were deleted (only the weights: the run, its numbers and the photos stay)."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.execute("INSERT INTO deleted_models(ts, username, version, run_id, bytes, sha256) VALUES(?,?,?,?,?,?)", (ts, user, version, run_id, size, sha))

    def deleted_versions(self):
        with self._c() as c:
            return {r["version"] for r in c.execute("SELECT version FROM deleted_models")}

    def _c(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _migrate(self):
        with self._c() as c:
            if "reason" not in [r["name"] for r in c.execute("PRAGMA table_info(approvals)")]:   # approvals made before "approve anyway" existed
                c.execute("ALTER TABLE approvals ADD COLUMN reason TEXT")   # a speed table made before the validation photos were stored
            if "val_photos" not in [r["name"] for r in c.execute("PRAGMA table_info(speed)")]:
                c.execute("ALTER TABLE speed ADD COLUMN val_photos INTEGER NOT NULL DEFAULT 0")
            have = [r["name"] for r in c.execute("PRAGMA table_info(speed)")]
            for col, kind in (("precision", "TEXT"), ("batch", "INTEGER"), ("imgsz", "INTEGER NOT NULL DEFAULT 640"), ("effects", "REAL NOT NULL DEFAULT 0")):
                if col not in have:
                    c.execute(f"ALTER TABLE speed ADD COLUMN {col} {kind}")

    def confirm_roles(self, roles, user):
        """The roles (train / validation / test / off) per display that the administrator confirmed: they are what the page starts with next time."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.executemany("INSERT INTO plan_roles(ts, username, display, role) VALUES(?,?,?,?)", [(ts, user, d, r) for d, r in roles.items()])

    def confirmed_roles(self):
        with self._c() as c:
            out = {}
            for r in c.execute("SELECT display, role FROM plan_roles ORDER BY id").fetchall():
                out[r["display"]] = r["role"]
            return out

    def set_added(self, photos, user, action):
        """action 'add' or 'remove': the new photos from the review that are (not) part of the next training."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.executemany("INSERT INTO pool_added(ts, username, photo, action) VALUES(?,?,?,?)", [(ts, user, ph, action) for ph in photos])

    def mark_trained(self, photos, job_id):
        """The new photos of the review that a SUCCESSFUL training used: from now on they are part of the data of their display (not "new" any more)."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.executemany("INSERT INTO pool_trained(ts, photo, job_id) VALUES(?,?,?)", [(ts, ph, job_id) for ph in dict.fromkeys(photos)])

    def trained_set(self):
        with self._c() as c:
            return {r["photo"] for r in c.execute("SELECT photo FROM pool_trained")}

    def added_set(self):
        with self._c() as c:
            state = {}
            for r in c.execute("SELECT photo, action FROM pool_added ORDER BY id").fetchall():
                state[r["photo"]] = r["action"]
        return {k for k, v in state.items() if v == "add"}

    def add_use(self, roles, source):
        """roles: {display: role}; recorded when a training is launched (even if it is cancelled or fails: the data was seen)."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.executemany("INSERT INTO display_use(ts, display, role, source) VALUES(?,?,?,?)", [(ts, d, r, source) for d, r in roles.items() if r in ("train", "validation", "test")])

    def use_history(self):
        with self._c() as c:
            out = {}
            # What config.yaml says
            for r in c.execute("SELECT display, role FROM display_use WHERE source NOT IN ('earlier V5 trainings', 'config.yaml') AND NOT (display = 'D3' AND role = 'test' AND source = 'earlier V4 trainings')").fetchall():
                out.setdefault(r["display"], set()).add(r["role"])
            return out

    def seed_speed(self):
        """The measured reference points, once (an empty table only)."""
        with _lock, self._c() as c:
            if c.execute("SELECT COUNT(*) FROM speed").fetchone()[0] == 0:
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                c.executemany("INSERT INTO speed(ts, gpu, tflops, size, photos, val_photos, sec_epoch, source) VALUES(?,?,?,?,?,?,?,?)",
                              [(ts, g, tf, sz, n, v, sec, "measured, V4 5-fold runs") for g, tf, sz, n, v, sec in REFERENCE])

    def seed_measured(self):
        """The later measured points, added once (also to a database that already has points)."""
        with _lock, self._c() as c:
            if c.execute("SELECT COUNT(*) FROM speed WHERE source = ?", (MEASURED_SOURCE,)).fetchone()[0] == 0:
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                c.executemany("INSERT INTO speed(ts, gpu, tflops, size, photos, val_photos, sec_epoch, precision, batch, source) VALUES(?,?,?,?,?,?,?,?,?,?)",
                              [(ts, g, tf, sz, n, v, sec, pr, bt, MEASURED_SOURCE) for g, tf, sz, n, v, sec, pr, bt in MEASURED])

    def add_speed(self, gpu, tflops, size, photos, sec_epoch, source, val_photos=0, precision=None, batch=None, imgsz=640, effects=0.0):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.execute("INSERT INTO speed(ts, gpu, tflops, size, photos, val_photos, sec_epoch, source, precision, batch, imgsz, effects) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ts, gpu, tflops, size, photos, val_photos, sec_epoch, source, precision, batch, imgsz, effects))

    def speed_points(self):
        with self._c() as c:
            return [dict(r) for r in c.execute("SELECT * FROM speed ORDER BY id").fetchall()]

    def epoch_estimate(self, size, train, val, tflops, effects=0.0, imgsz=640, gpu="", precision="", batch=None):
        """(estimated seconds per epoch or None, rough)"""
        work = lambda n, v, e, px: (n + VAL_WEIGHT * v) * (1 + EFFECTS_COST * max(0.0, e or 0.0)) * ((px or 640) / 640) ** 2
        pts = [p for p in self.speed_points() if p["size"] == size and p["photos"] > 0]
        per_unit = lambda p: p["sec_epoch"] / work(p["photos"], p["val_photos"], p["effects"], p["imgsz"])
        same = [p for p in pts if gpu and gpu_key(p["gpu"]) == gpu_key(gpu)]
        exact = [p for p in same if point_precision(p) == precision]
        with_batch = [p for p in exact if batch and p["batch"] == batch]
        chosen = (with_batch or exact or same)[-RECENT_POINTS:]
        if chosen:
            k = sum(per_unit(p) for p in chosen) / len(chosen)
            rough = not exact or bool(batch and not with_batch)
        elif pts and tflops:
            k = sum(per_unit(p) * (p["tflops"] / tflops) ** CROSS_GPU for p in pts) / len(pts)
            rough = True
        else:
            return None, True
        return k * work(train, val, effects, imgsz), rough

    def epoch_seconds(self, *a, **k):
        return self.epoch_estimate(*a, **k)[0]

    def add_run(self, user, size, tag, val_set, params, metrics, per_class, note, weights, sha, nbytes):
        """weights: path of the stored file relative to the data folder (the file is saved BEFORE the row is written; the table is append-only)."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            cur = c.execute("INSERT INTO runs(ts, username, size, tag, val_set, params, metrics, per_class, weights, sha256, bytes, note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (ts, user, size, tag, val_set, json.dumps(params), json.dumps(metrics), json.dumps(per_class), weights, sha, nbytes, note))
            return cur.lastrowid

    def runs(self):
        with self._c() as c:
            rows = c.execute("SELECT r.*, (SELECT version FROM approvals a WHERE a.run_id = r.id ORDER BY a.id DESC LIMIT 1) AS version, (SELECT reason FROM approvals a WHERE a.run_id = r.id ORDER BY a.id DESC LIMIT 1) AS approval_reason FROM runs r ORDER BY r.id DESC").fetchall()
        return [self._dict(r) for r in rows]

    def run(self, rid):
        return next((r for r in self.runs() if r["id"] == rid), None)

    @staticmethod
    def _dict(r):
        d = dict(r)
        for k in ("params", "metrics", "per_class"):
            d[k] = json.loads(d[k]) if d.get(k) else ({} if k != "per_class" else [])
        return d

    def approve(self, rid, user, version, reason=""):
        """reason: only for an approval WITHOUT the gates ("approve anyway"): why the administrator approved it."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, self._c() as c:
            c.execute("INSERT INTO approvals(run_id, ts, username, version, reason) VALUES(?,?,?,?,?)", (rid, ts, user, version, reason or None))


def _num(v, lo=0.0, hi=1.0):
    try:
        x = float(str(v).replace(",", ".").strip())
    except ValueError:
        return None
    return x if lo <= x <= hi else None


def parse_args_yaml(raw):
    """Only the known training parameters of an Ultralytics args.yaml (plain numbers and short words), nothing else."""
    try:
        d = yaml.safe_load(raw) or {}
    except yaml.YAMLError:
        return None
    if not isinstance(d, dict):
        return None
    out = {}
    for k in PARAM_KEYS:
        v = d.get(k)
        if isinstance(v, bool) or isinstance(v, (int, float)):
            out[k] = v
        elif isinstance(v, str) and len(v) <= 40 and re.fullmatch(r"[A-Za-z0-9_.+-]*", v):
            out[k] = v
    return out


def parse_per_class(raw, classes):
    """CSV with the columns cls, n_gt, AP50 (the per-class file of compare/evaluate_common.py)"""
    try:
        rows = list(csv.DictReader(io.StringIO(raw)))
    except csv.Error:
        return None
    acc = {}
    for r in rows:
        c, ap, n = r.get("cls"), _num(r.get("AP50"), 0, 1), _num(r.get("n_gt"), 0, 10 ** 6)
        if c in classes and ap is not None:
            acc.setdefault(c, []).append((ap, n or 0))
    if not acc:
        return None
    return [{"cls": c, "n": int(sum(n for _, n in v)), "ap50": round(sum(a for a, _ in v) / len(v), 4)} for c, v in sorted(acc.items(), key=lambda x: classes.index(x[0]))]


def changed_params(params):
    """The parameters that differ from our recipe: [{key, value, recipe}]."""
    return [{"key": k, "value": params[k], "recipe": RECIPE[k]} for k in RECIPE if k in params and params[k] != RECIPE[k]]


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def parse_train_log(text, classes):
    """What an Ultralytics console log says about a finished training: (info, error)"""
    lines = []
    for raw in ANSI_RE.sub("", text).split("\n"):
        seg = [x for x in raw.split("\r") if x.strip()]
        if seg:
            lines.append(seg[-1].strip())
    num = r"(\d*\.?\d+(?:e-?\d+)?)"
    row = re.compile(r"^(\S+)\s+(\d+)\s+(\d+)\s+" + (num + r"\s+") * 7 + num + r"$")   # name images instances, then Box P R mAP50 mAP50-95 and Mask P R mAP50 mAP50-95
    starts = [l for l in lines if l.startswith("engine/trainer:")]
    if not starts:
        return None, "This does not look like a training log of Ultralytics (no 'engine/trainer:' line with the options)."
    if len(starts) > 1:
        return None, f"This log has {len(starts)} trainings in one file (for example several folds). Add one log per training."
    args = starts[0]
    kv = dict(re.findall(r"(\w+)=([^,\s]+)", args))
    model = Path(kv.get("model", "")).name
    size = "x" if "26x" in model or "yolo26x" in model else ("s" if "26s" in model else "")
    if not size:
        return None, f"The model in the log ({model or 'none'}) is not yolo26s-seg or yolo26x-seg."
    params = {k: (v == "True" if v in ("True", "False") else int(v) if re.fullmatch(r"-?\d+", v) else float(v) if re.fullmatch(r"-?\d*\.\d+(e-?\d+)?", v) else v) for k, v in kv.items() if k in PARAM_KEYS and len(v) <= 40}
    params["model"] = model
    final_at = max((i for i, l in enumerate(lines) if l.startswith("Validating ")), default=None)
    epoch_rows = [(i, row.match(l)) for i, l in enumerate(lines) if (final_at is None or i < final_at) and l.startswith("all ") and row.match(l)]
    if not epoch_rows:
        return None, "The log has no validation results (the lines with 'all' and the Mask columns)."
    best = max((float(m.group(10)), float(m.group(11))) for _, m in epoch_rows)
    final = next((row.match(l) for l in lines[final_at:] if l.startswith("all ") and row.match(l)), None) if final_at is not None else None
    map50, map5095 = (float(final.group(10)), float(final.group(11))) if final else best
    per = []
    if final_at is not None:
        start = next((i for i in range(final_at, len(lines)) if lines[i].startswith("all ")), None)
        for l in lines[start + 1:] if start is not None else []:
            m = row.match(l)
            if m and m.group(1) in classes:
                per.append({"cls": m.group(1), "n": int(m.group(3)), "ap50": float(m.group(10))})
            elif l.startswith("Speed:"):
                break
    gpu = re.search(r"CUDA:\d+ \(([^,)]+)", "\n".join(lines[:6]))
    gpu = gpu.group(1).strip() if gpu else ""
    tf = next((v for k, v in TFLOPS.items() if gpu.upper().endswith(k) or k in gpu.upper()), None)
    scans = [int(m.group(1)) for l in lines[:80] for m in [re.search(r"Scanning .*? (\d+) images", l)] if m]
    hrs = re.search(r"(\d+) epochs completed in ([\d.]+) hours", "\n".join(lines))
    done = len(epoch_rows)
    return {"size": size, "params": params, "map50": map50, "map50_95": map5095, "per_class": per, "epochs": done, "gpu": gpu, "tflops": tf,
            "photos": scans[0] if scans else 0, "val_photos": scans[1] if len(scans) > 1 else 0, "seconds_epoch": round(float(hrs.group(2)) * 3600 / int(hrs.group(1)), 1) if hrs else None}, ""


def gates(store, run):
    """Gates of D10 against the latest APPROVED run of the same size on the SAME validation set"""
    m = run["metrics"]
    ref = next((r for r in store.runs() if r["version"] and r["size"] == run["size"] and r["id"] != run["id"] and (r["val_set"] or "") == (run["val_set"] or "")), None)
    other = next((r for r in store.runs() if r["version"] and r["size"] == run["size"] and r["id"] != run["id"]), None)
    checks = []
    for name, key in (("Mask mAP50", "map50"), ("Lamp recall (conf 0.10)", "lamp_recall")):
        v, rv = m.get(key), (ref["metrics"].get(key) if ref else None)
        state = "none" if (ref is None or rv is None) else ("ok" if v is not None and v >= rv else "fail")
        checks.append({"name": name, "value": v, "ref": rv, "state": state})
    why = ""
    if run.get("version"):
        why = "This run is already approved."
    elif not run.get("weights"):
        why = "No weights file."
    elif m.get("map50") is None or m.get("lamp_recall") is None:
        why = "mAP50 and lamp recall are required to approve."
    elif ref is None and other is not None:
        why = f"The reference model ({other['version']}) was measured on another validation set ({other['val_set'] or 'unnamed'}): compare on the same set."
    elif any(c["state"] == "fail" for c in checks):
        why = "A gate failed: the new model is lower than the reference."
    # "Approve anyway"
    can_override = bool(why) and not run.get("version") and bool(run.get("weights")) and not any(c["state"] == "fail" for c in checks)
    return {"reference": ref, "checks": checks, "can_approve": not why, "why": why, "can_override": can_override}


def pool_summary(settings):
    """What the training pool holds (images, instances per class, photos per display, lamp instances)."""
    root = settings.data_dir / "training_pool"
    f = root / "metadata.csv"
    out = {"images": 0, "classes": [], "displays": {}, "lamps": 0, "labels": 0}
    if not f.exists():
        return out
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    inst, imgs = {}, {}
    for r in rows:
        out["images"] += 1
        d = r.get("display_id", "")
        out["displays"][d] = out["displays"].get(d, 0) + 1
        lab = root / "labels" / (Path(r["image"]).stem + ".txt")
        seen = set()
        for line in lab.read_text().splitlines() if lab.exists() else []:
            p = line.split()
            if p and p[0].isdigit() and int(p[0]) < len(settings.classes):
                c = settings.classes[int(p[0])]
                inst[c] = inst.get(c, 0) + 1
                seen.add(c)
        for c in seen:
            imgs[c] = imgs.get(c, 0) + 1
    out["classes"] = [{"cls": c, "instances": inst.get(c, 0), "photos": imgs.get(c, 0), "lamp": c in settings.hazard_classes} for c in settings.classes]
    out["labels"] = sum(inst.values())
    out["lamps"] = sum(inst.get(c, 0) for c in settings.hazard_classes)
    out["displays"] = dict(sorted(out["displays"].items()))
    return out


_gpu = {"t": 0, "v": None}
CORES_PER_SM = {(6, 0): 64, (6, 1): 128, (7, 0): 64, (7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 9): 128, (9, 0): 128}


def tflops_of(name, sm_count=None, capability=None, clock_mhz=None):
    """FP32 TFLOPS: from the table by name"""
    n = (name or "").upper().replace("NVIDIA", "").replace("GEFORCE", "").replace("LAPTOP", "").replace("GPU", "")
    n = " ".join(n.split())
    hit = [k for k in TFLOPS if k in n and not (k + " TI" in n and not k.endswith("TI"))]
    if hit:
        return TFLOPS[max(hit, key=len)]
    cps = CORES_PER_SM.get(capability)
    return round(2 * sm_count * cps * clock_mhz / 1e6, 1) if (sm_count and cps and clock_mhz) else None


def classify_gpu(name, mem_bytes, capability, tflops):
    """Compatibility from the memory: which model sizes can be trained here, and the largest batch size each allows (1 on the smaller cards, None = free)."""
    gib = mem_bytes / 2 ** 30
    can = [k for k in ("s", "x") if gib >= MIN_VRAM_GIB[k] and max_batch(k, gib) >= MIN_BATCH[k]]
    nominal = int(-(-gib // 1))
    return {"ok": bool(can), "name": name, "gb": nominal, "capability": capability, "tflops": tflops, "trains": can,
            "gib": round(gib, 1), "batch_max": {k: max_batch(k, gib) for k in can},
            "reason": "" if can else f"It has {nominal} GB of GPU memory: the small model needs at least {MIN_VRAM_NOMINAL['s']} GB."}


def arch_supported(cap, arch_list):
    """True when the PyTorch build has code this GPU can run"""
    for a in arch_list:
        m = re.fullmatch(r"sm_(\d)(\d)", a)
        if m and int(m.group(1)) == cap[0] and int(m.group(2)) <= cap[1]:
            return True
    return False


def parse_lspci(out):
    """The GPUs that are not NVIDIA in the output of `lspci -mm` (for example the integrated Radeon Vega): listed for information, they cannot train."""
    found = []
    for line in out.splitlines():
        parts = re.findall(r'"([^"]*)"', line)
        if len(parts) >= 3 and re.search(r"VGA|3D|Display", parts[0]):
            vendor, dev = parts[1], parts[2]
            if "NVIDIA" in vendor.upper():
                continue
            short = "AMD" if ("AMD" in vendor or "ATI" in vendor) else ("Intel" if "Intel" in vendor else vendor.split(",")[0])
            m = re.search(r"\[([^\]]+)\]", dev)
            name = (m.group(1).split("/")[0].strip() if m else dev)
            found.append({"id": f"other-{len(found)}", "kind": "other", "ok": False, "trains": [], "name": f"{short} {name}", "gb": None, "tflops": None, "batch_max": {},
                          "reason": "Training needs an NVIDIA GPU (CUDA)."})
    return found


def other_gpus():
    import subprocess
    try:
        return parse_lspci(subprocess.run(["lspci", "-mm"], capture_output=True, text=True, timeout=5).stdout)
    except (OSError, subprocess.SubprocessError):
        return []


_reserved = {"id": ""}   # the GPU kept for SAM (CVAT): it is not offered to Training


def gpu_list():
    """The GPUs a training may use: all of the machine except the one reserved for SAM."""
    gs = _gpu_all()
    r = _reserved["id"]
    out = [g for g in gs if not (r and g["id"] == r)]
    if len(out) != len(gs) and not any(g["kind"] == "nvidia" for g in out):
        out.insert(0, {"id": "none", "kind": "nvidia", "ok": False, "trains": [], "name": "NVIDIA GPU", "gb": None, "tflops": None, "batch_max": {},
                       "reason": "The only NVIDIA GPU is reserved for SAM (CVAT). Release it in Edit profile to train."})
    return out


def _gpu_all():
    """All the GPUs of this machine: the NVIDIA ones PyTorch can see (with memory and what each can train) and the others (cannot train)."""
    if _gpu["v"] is not None and time.time() - _gpu["t"] < 60:
        return _gpu["v"]
    out = []
    try:
        import subprocess

        import torch
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            uid = f"GPU-{p.uuid}" if getattr(p, "uuid", None) else str(i)
            if not arch_supported((p.major, p.minor), torch.cuda.get_arch_list()):
                out.append({"id": uid, "kind": "nvidia", "ok": False, "trains": [], "name": p.name, "gb": int(-(-(p.total_memory / 2 ** 30) // 1)), "tflops": None, "batch_max": {},
                            "reason": f"This PyTorch build has no code for this GPU (compute capability {p.major}.{p.minor}); install a build that supports it."})
                continue
            clock = None
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits", "-i", uid], capture_output=True, text=True, timeout=5).stdout.split()
                clock = float(o[0]) if o else None
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            out.append({**classify_gpu(p.name, p.total_memory, (p.major, p.minor), tflops_of(p.name, p.multi_processor_count, (p.major, p.minor), clock)), "id": uid, "kind": "nvidia"})
    except Exception as e:   # noqa: BLE001 - any failure of the check is shown, not raised
        out = [{"id": "none", "kind": "nvidia", "ok": False, "trains": [], "name": "GPU check", "gb": None, "tflops": None, "batch_max": {}, "reason": f"The GPU check failed: {type(e).__name__}."}]
    out += other_gpus()
    if not any(g["kind"] == "nvidia" for g in out):
        out.insert(0, {"id": "none", "kind": "nvidia", "ok": False, "trains": [], "name": "NVIDIA GPU", "gb": None, "tflops": None, "batch_max": {},
                       "reason": "No NVIDIA GPU usable for training was found (no GPU, no driver, or a PyTorch without CUDA)."})
    _gpu.update(t=time.time(), v=out)
    return out


def gpu_info(sel=None):
    """The GPU chosen on the page (any listed one, even if it cannot train: the page then says why), else the first that can train, else the first one listed"""
    gs = gpu_list()
    return next((g for g in gs if sel and g["id"] == sel), None) or next((g for g in gs if g["ok"]), None) or gs[0]


def fmt_duration(sec):
    """'40 s', '12 min' or '2 h 10 min' (seconds up to 1 minute, minutes up to 5, then rounded to 5 minutes)."""
    if sec < 60:
        return f"{max(1, int(sec))} s"
    if sec < 300:
        return f"{int(round(sec / 60))} min"
    m = int(round(sec / 60 / 5)) * 5
    return f"{m} min" if m < 60 else (f"{m // 60} h" + (f" {m % 60} min" if m % 60 else ""))


KEEP_DAYS = 7   # a model can only be deleted when no station has run it for this long


def _utc(ts):
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def model_use(settings):
    """{version: last moment a station ran it} ('now' = it runs now) and the versions with an open order, from the model distribution database."""
    db = settings.data_dir / "modelsync.db"
    now = datetime.now(timezone.utc)
    state = {r["station_id"]: r for r in _query(db, "SELECT station_id, ts, model_version FROM station_state")}
    held = set()   # every model the stations hold (both sizes), not only the one in use
    for r in _query(db, "SELECT models_json FROM station_state WHERE models_json IS NOT NULL"):
        try:
            held |= {m["version"] for m in json.loads(r["models_json"]).values()}
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
    seq = {}
    for r in _query(db, "SELECT c.station_id, c.version, e.ts FROM command_events e JOIN commands c ON c.id = e.command_id WHERE e.status = 'active' ORDER BY e.ts, e.id"):
        seq.setdefault(r["station_id"], []).append((r["version"], _utc(r["ts"])))
    last, current = {}, set()
    for st, items in seq.items():
        for i, (ver, ts) in enumerate(items):
            if ts is None:
                continue
            if i + 1 < len(items) and items[i + 1][1]:
                end = items[i + 1][1]
            else:
                cur = state.get(st)
                end = now if cur and cur["model_version"] == ver else (_utc(cur["ts"]) if cur else None) or ts
            last[ver] = max(last.get(ver, end), end)
    for r in state.values():
        if r["model_version"]:
            current.add(r["model_version"])
            last[r["model_version"]] = now
    for v in held:
        current.add(v)
        last[v] = now
    opened = {r["version"] for r in _query(db, "SELECT version FROM commands WHERE status IN ('pending','sent','downloading')")}
    return last, current, opened


def model_performance(settings):
    """Per model version, what the operators answered to hazard alerts and how they ended"""
    db = settings.data_dir / "trace.db"
    rows = {}
    for r in _query(db, "SELECT model_name, model_version, COUNT(*) n, SUM(hazard_present) alerts FROM requests GROUP BY model_name, model_version"):
        rows[(r["model_name"], str(r["model_version"]))] = {"name": r["model_name"], "version": str(r["model_version"]), "n": r["n"], "alerts": r["alerts"] or 0, "confirmed": 0, "covered": 0, "false_alarm": 0,
                                                            "lamp_missed": 0, "wrong_class": 0, "wrong_pose": 0, "other": 0}
    for r in _query(db, "SELECT q.model_name, q.model_version, d.decision, COUNT(*) n FROM hazard_decisions d JOIN requests q ON q.request_id = d.request_id "
                        "WHERE d.id = (SELECT MAX(id) FROM hazard_decisions WHERE request_id = d.request_id) GROUP BY q.model_name, q.model_version, d.decision"):
        k, col = rows.get((r["model_name"], str(r["model_version"]))), {"confirmed": "confirmed", "confirmed_not_accessible": "covered", "false_alarm": "false_alarm"}.get(r["decision"])
        if k and col:
            k[col] += r["n"]
    for r in _query(db, "SELECT q.model_name, q.model_version, r.type, COUNT(*) n FROM reports r JOIN requests q ON q.request_id = r.request_id GROUP BY q.model_name, q.model_version, r.type"):
        k = rows.get((r["model_name"], str(r["model_version"])))
        if k:
            k[{"lamp_not_detected": "lamp_missed", "wrong_class": "wrong_class", "wrong_pose": "wrong_pose"}.get(r["type"], "other")] += r["n"]
    out = sorted(rows.values(), key=lambda x: (-x["n"], x["version"]))
    for k in out:
        k["no_answer"] = max(0, k["alerts"] - k["confirmed"] - k["covered"] - k["false_alarm"])
    return out


def perf_cases(settings, version, limit=60):
    """The photos of one model version that matter for its performance: every hazard alert and every report of a problem, newest first, with how it ended."""
    db = settings.data_dir / "trace.db"
    reps = {}
    for r in _query(db, "SELECT r.request_id, r.type FROM reports r JOIN requests q ON q.request_id = r.request_id WHERE q.model_version = ?", (version,)):
        reps.setdefault(r["request_id"], []).append(r["type"])
    dec = {r["request_id"]: r["decision"] for r in _query(db, "SELECT d.request_id, d.decision FROM hazard_decisions d JOIN requests q ON q.request_id = d.request_id WHERE q.model_version = ? "
                                                              "AND d.id = (SELECT MAX(id) FROM hazard_decisions WHERE request_id = d.request_id)", (version,))}
    names = {"lamp_not_detected": "lamp missed", "wrong_class": "wrong class", "wrong_pose": "wrong pose", "other": "other problem"}
    out = []
    for r in _query(db, "SELECT request_id, ts, station_id, hazard_present FROM requests WHERE model_version = ? ORDER BY ts DESC", (version,)):
        rid = r["request_id"]
        if not r["hazard_present"] and rid not in reps:
            continue
        what = []
        if r["hazard_present"]:
            what.append({"confirmed": "alert: lamp there", "confirmed_not_accessible": "alert: lamp covered", "false_alarm": "alert: false alarm"}.get(dec.get(rid), "alert: no answer yet"))
        what += [names.get(t, "other problem") for t in reps.get(rid, [])]
        ok = r["hazard_present"] and dec.get(rid) in ("confirmed", "confirmed_not_accessible") and rid not in reps
        out.append({"ts": r["ts"].replace("T", " ")[:16], "station": r["station_id"], "what": ", ".join(what), "good": bool(ok), "bad": rid in reps or dec.get(rid) == "false_alarm"})
        if len(out) >= limit:
            break
    return out


def models_table(settings, store):
    """Versions in the model store: run they came from (if any) and the stations that run them now."""
    ms = ModelStore(settings.data_dir / "model_store")
    run_of = {r["version"]: r for r in store.runs() if r["version"]}
    on = {}
    for r in _query(settings.data_dir / "modelsync.db", "SELECT station_id, model_version FROM station_state"):
        on.setdefault(r["model_version"], []).append(r["station_id"])
    last, current, opened = model_use(settings)
    now = datetime.now(timezone.utc)
    out = []
    for v in ms.versions():
        r = run_of.get(v["version"])
        m = r["metrics"] if r else {}
        made = datetime.fromtimestamp((ms.root / v["dir"] / "model.yaml").stat().st_mtime, timezone.utc)
        out.append({**v, "run": r["id"] if r else None, "map50": m.get("map50", v.get("map50")), "lamp_recall": m.get("lamp_recall"), "val_set": r["val_set"] if r else "",
                    "stations": sorted(on.get(v["version"], [])), "size_class": v.get("size") or "", "tag": r["tag"] if r else "", "made": made, "last_used": last.get(v["version"]),
                    "open_order": v["version"] in opened})
    newest = {}
    for m in out:   # the newest model of each size stays: the server never ends without one
        k = m["size_class"] or m["name"]
        if k not in newest or m["made"] > newest[k]["made"]:
            newest[k] = m
    for m in out:
        ref = m["last_used"] or m["made"]
        if m["stations"] or m["version"] in current:
            m["why_keep"] = "Running on a station."
        elif m["open_order"]:
            m["why_keep"] = "A station has an open order for it."
        elif newest[m["size_class"] or m["name"]] is m:
            m["why_keep"] = "The newest model of its size."
        elif now - ref < timedelta(days=KEEP_DAYS):
            m["why_keep"] = f"Used or made in the last {KEEP_DAYS} days."
        else:
            m["why_keep"] = ""
        used = m["last_used"]
        m["used_text"] = "running now" if m["stations"] else (used.strftime("%Y-%m-%d") if used else "never")
    out.sort(key=lambda x: x["version"], reverse=True)
    return out


def install_training_pages(app, settings, session_of, ppage, penv, CSP, checked_form, log, ip_of, password_ok, request_form):
    store = TrainingStore(settings.data_dir / "training.db")
    _reserved["id"] = store.sam_gpu()[0]
    store.seed_speed()
    store.seed_measured()
    classes = list(settings.classes)
    hdr = {"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    cfg = (settings.admin or {}).get("training") or {}
    max_mb = int(cfg.get("max_upload_mb") or MAX_UPLOAD_MB)
    val_default = str(cfg.get("val_set") or "")

    def runs_view():
        out, gone = [], store.deleted_versions()
        for r in store.runs():
            g = gates(store, r)
            out.append({**r, "changed": changed_params(r["params"]), "gate": g, "ok_all": all(c["state"] != "fail" for c in g["checks"]), "deleted": r["version"] in gone,
                        "job": int(r["tag"][11:]) if (r["tag"] or "").startswith("server job ") and (r["tag"] or "")[11:].isdigit() else 0})
        return out

    tcfg = cfg
    jobs = training_jobs.JobStore(settings.data_dir / "training.db")
    trainer = training_jobs.Trainer(settings, store, jobs, tcfg, gpu_info, watch=bool(cfg.get("watch", True)))
    app.state.trainer = trainer   # tests drive poll() by hand

    def cross_validations():
        groups = list(dict.fromkeys(j["form"]["cv_group"] for j in jobs.jobs(10 ** 6) if j["form"].get("cv_group")))
        return [training_jobs.cv_summary(jobs.cv_jobs(g)) for g in groups]

    def models_page(s, status=200, **ctx):
        allm = models_table(settings, store)
        rank = top_models(settings, limit=50)
        mp = {m["version"]: m["map50"] for m in allm}
        for r in rank["top"]:   # the validation mAP50 of the store
            r["map50"] = mp.get(r["version"], r["map50"])
        return ppage("models.html", s, status, active="Models", models=[m for m in allm if m["stations"]], avail=allm, rank=rank, keep_days=KEEP_DAYS, updated=datetime.now().strftime("%H:%M:%S"), runs=runs_view(), cvs=cross_validations(), val_default=val_default,
                     sizes=SIZES, max_mb=max_mb, msg_reg=ctx.get("msg_reg", ""), msg_log=ctx.get("msg_log", ""), err_log=ctx.get("err_log", ""), form_log=ctx.get("form_log", {}), err_reg=ctx.get("err_reg", ""), msg_appr=ctx.get("msg_appr", ""), err_appr=ctx.get("err_appr", ""), form=ctx.get("form", {}))

    DEFAULTS = {**RECIPE, **plan.EXTRA_DEFAULTS}

    def time_range(size, counts, gpu, effects, imgsz, batch, epochs):
        """{"low", "high", "rough"} of one training per entry of `counts` (a cross-validation: one per fold)"""
        ests = [store.epoch_estimate(size, c["train"]["photos"], c["validation"]["photos"], gpu.get("tflops"), effects, imgsz,
                                     gpu=gpu.get("name"), precision=trainer.precision(gpu.get("name")), batch=batch) for c in counts]
        if not ests or not all(e[0] for e in ests):
            return {"low": None, "high": None, "rough": True}
        total = sum(e[0] for e in ests) * epochs
        return {"low": fmt_duration(total * EARLY_STOP_SHARE[size]), "high": fmt_duration(total), "rough": any(e[1] for e in ests)}

    def estimate(form):
        """Everything the page derives from the form: plan counts, parameter values and errors, model, batch limit and the time estimate."""
        pl = plan.build_plan(settings, store, tcfg, form)
        gpu = gpu_info(form.get("gpu"))
        size = form.get("model") if form.get("model") in gpu.get("trains", []) else (gpu["trains"][0] if gpu.get("trains") else "")
        vals, perr = plan.parse_params(form, DEFAULTS) if pl["posted"] else (dict(DEFAULTS), {})
        imgsz = vals["imgsz"]
        bmax = max_batch(size, gpu["gib"], imgsz) if (size and gpu.get("gib")) else None   # the largest batch size that fits in this GPU's memory (estimate)
        defaults = {**DEFAULTS, "batch": min(DEFAULTS["batch"], max(1, bmax))} if bmax is not None else DEFAULTS
        if pl["posted"] and not form.get("p_batch", "").strip():
            vals["batch"] = defaults["batch"]
        elif not pl["posted"]:
            vals["batch"] = defaults["batch"]
        if bmax == 0:
            perr["imgsz"] = f"Image size {imgsz} needs at least {needed_gb(size, 1, imgsz)} GB of GPU to train."
        elif bmax and vals["batch"] > bmax:
            perr["batch"] = f"Batch size {vals['batch']} needs at least {needed_gb(size, vals['batch'], imgsz)} GB of GPU to train with the resolution selected."
        elif size and vals["batch"] < MIN_BATCH[size]:
            perr["batch"] = f"{SIZES[size]} needs a batch size of at least {MIN_BATCH[size]}: choose {SIZES['s']} for batch size {vals['batch']}."
        effects = sum(vals.get(k, 0) for k in ("noise_p", "flare_p", "shadow_p", "fog_p"))
        kind = "cv" if form.get("kind") == "cv" else "single"
        folds = []
        if kind == "cv":   # one training per fold: the time is the sum of the folds
            folds, problems = plan.cv_folds(settings, store, tcfg, form)
            pl = {**pl, "problems": problems}
        counts = [f["plan"]["count"] for f in folds] if kind == "cv" else [pl["count"]]
        times = time_range(size, counts, gpu, effects, imgsz, vals["batch"], vals["epochs"]) if size else {"low": None, "high": None, "rough": True}
        est = {**times, "kind": kind, "folds": [f["display"] for f in folds], "problems": pl["problems"] if kind == "cv" else []}
        return pl, gpu, size, bmax, defaults, vals, perr, est

    def server_page(*a, **k):   # a message about launching or stopping a training is shown in the "This server" card
        return train_page(*a, where="server", **k)

    def jobs_view():
        recent = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
        js = [j for j in jobs.jobs(training_jobs.LOOK_BACK) if j["status"] in ("scheduled", "running", "queued") or (j["status"] in ("failed", "finished") and (j.get("last_ts") or "") >= recent)]
        groups = list(dict.fromkeys(j["form"]["cv_group"] for j in jobs.jobs(training_jobs.LOOK_BACK) if j["form"].get("cv_group")))
        cvs = []
        for g in groups:   # one row per cross-validation: while it is open, and 24 hours after its last change
            members = jobs.cv_jobs(g)
            c = training_jobs.cv_summary(members)
            if c["state"] in ("running", "scheduled", "waiting") or max(m.get("last_ts") or "" for m in members) >= recent:
                run = next((m for m in members if m["status"] == "running"), None)
                c["progress"] = trainer.progress(run) if run else None
                cvs.append(c)
        js = [j for j in js if not j["form"].get("cv_group")]
        for j in js:
            j["progress"] = trainer.progress(j) if j["status"] == "running" else None
            if j["progress"]:
                pr = j["progress"]
                pr["elapsed_txt"], pr["left_txt"] = fmt_duration(pr["elapsed"]), (fmt_duration(pr["remaining"]) if pr["remaining"] else None)
            j["when"] = (j["scheduled_for"] or "").replace("T", " ").rstrip("Z")[:16]
            j["time"] = j["ts"].replace("T", " ").rstrip("Z")[:16]
            m = re.search(r"mAP50 ([0-9.]+)", j.get("detail") or "") if j["status"] == "finished" else None
            j["map"] = m.group(1) if m else ""
        return {"jobs": js, "cvs": cvs, "running": next((j for j in js if j["status"] == "running"), None), "blocked": trainer.can_start(gpu_info().get("id"))}

    def job_detail(jid):
        """What the window of a training shows: its data (monitors per role), the main parameters and a simple time phrase."""
        job = jobs.get(jid)
        if job is None:
            return None
        form = {**job["form"], "plan": "1"}
        pl = plan.build_plan(settings, store, tcfg, form)
        roles = {r: [f"{x['display']} ({x['base'] + x['pool_in']})" for x in pl["rows"] if x["role"] == r] for r in ("train", "validation", "test")}
        added = sum(1 for k in job["form"] if k.startswith("inc_")) if job["form"].get("snap") else sum(1 for p in pl["pool"] if p["included"])
        defaults = {**DEFAULTS}
        changed = [f"{k} {job['params'][k]}" for k in defaults if k in job["params"] and job["params"][k] != defaults[k]]
        gpu = gpu_info(job["form"].get("gpu")) if job["form"].get("gpu") else gpu_info()
        status, phrase = job["status"], ""
        if status == "running":
            pr = trainer.progress(job)
            phrase = (fmt_duration(pr["remaining"]) + " left") if pr["remaining"] else "starting..."
            job["progress"] = pr
        elif status in ("scheduled", "queued"):
            effects = sum(job["params"].get(k, 0) for k in ("noise_p", "flare_p", "shadow_p", "fog_p"))
            t = time_range(job["size"], [pl["count"]], gpu, effects, job["params"].get("imgsz", 640), job["params"].get("batch"), job["params"]["epochs"])
            est = time_text(t) if t["low"] else ""
            phrase = (f"starts {job['scheduled_for'].replace('T', ' ').rstrip('Z')[:16]} UTC" if job["scheduled_for"] else "starting") + (f", estimated time {est}" if est else "")
        job["when"] = (job["scheduled_for"] or "").replace("T", " ").rstrip("Z")[:16]
        return {"j": job, "roles": roles, "added": added, "changed": changed, "phrase": phrase, "gpu": job["run"].get("gpu") or gpu.get("name"), "epochs": job["params"].get("epochs"), "batch": job["params"].get("batch"), "imgsz": job["params"].get("imgsz", 640)}

    def train_page(s, status=200, form=None, where="data", **ctx):
        form = form or {}
        pl, gpu, size, bmax, defaults, vals, perr, est = estimate(form)
        changed = [{"key": k, "value": vals[k], "default": defaults[k]} for k in defaults if k in vals and vals[k] != defaults[k]]
        return ppage("training.html", s, status, active="Training", jv=jobs_view(), gpus=gpu_list(), pl=pl, params=plan.PARAMS, vals=vals, perr=perr, defaults=defaults, changed=changed, roles=plan.CV_ROLES if est["kind"] == "cv" else plan.ROLES, gpu=gpu, size=size, sizes=SIZES, est=est, bmax=bmax, bmin=MIN_BATCH.get(size, 1), errors=list(perr.values()) + est["problems"],
                     need_gb={k: MIN_VRAM_NOMINAL[k] for k in SIZES},
                     cv_problems=est["problems"], blocked=trainer.can_start(gpu.get("id")) if gpu.get("ok") else "", sch_min=(datetime.now() + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M"), msg=ctx.get("msg", ""), err=ctx.get("err", ""), where=where)

    @app.get("/admin/training", include_in_schema=False)
    def training_get(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        rid = request.query_params.get("run", "")
        if rid.isdigit() and store.run(int(rid)) is not None:   # "Want to retrain?" from a run
            form, n = recipe_form(int(rid)), int(rid)
            return train_page(s, form=form, msg=f"The recipe of run {n} was copied: change what you want and press Train now.")
        return train_page(s)

    def recipe_form(rid):
        """The posted-form fields that reproduce a run: model, its parameters and the roles of the monitors when the run was trained on this server."""
        r = store.run(rid)
        form = {"plan": "1", "model": r["size"]}
        for key, label, kind, lo, hi, step, note in plan.PARAMS:
            if key in (r["params"] or {}) and not isinstance(r["params"][key], bool):
                form["p_" + key] = str(r["params"][key])
        tag = r["tag"] or ""
        job = jobs.get(int(tag[11:])) if tag.startswith("server job ") and tag[11:].isdigit() else None
        if job:
            form.update({k: v for k, v in job["form"].items() if k.startswith("role_")})
        return form

    def run_page(s, rid, status=200, **ctx):
        r = store.run(rid)
        if r is None:
            return Response("Unknown run.", status_code=404, headers={"Cache-Control": "no-store"})
        return ppage("run.html", s, status, active="Models", r=r, gate=gates(store, r), changed=changed_params(r["params"]), recipe=RECIPE, lamp=[x for x in r["per_class"] if x["cls"] in settings.hazard_classes],
                     msg_appr=ctx.get("msg_appr", ""), err_appr=ctx.get("err_appr", ""))

    def render_server(s, f):
        f["plan"] = "1"
        pl, gpu, size, bmax, defaults, vals, perr, est = estimate(f)
        return HTMLResponse(penv.get_template("_server.html").render(gpu=gpu, gpus=gpu_list(), sizes=SIZES, size=size, need_gb={k: MIN_VRAM_NOMINAL[k] for k in SIZES}, est=est, errors=list(perr.values()) + pl["problems"], cv_problems=est["problems"],
                                                                      vals=vals, bmax=bmax, jv=jobs_view(), blocked=trainer.can_start(gpu.get("id")) if gpu.get("ok") else "", csrf=s["csrf"]), headers=hdr)

    @app.post("/admin/training/estimate", include_in_schema=False)
    async def training_estimate(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"}) if s is None and deny.status_code == 303 else deny
        return render_server(s, f)

    @app.post("/admin/part/server", include_in_schema=False)   # HTMX, every 10 s: the same card, so "Train now" follows the GPU (busy or free)
    async def part_server(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        from urllib.parse import parse_qs
        f = {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8", "replace")).items()}
        if not hmac.compare_digest(f.get("csrf", ""), s["csrf"]):
            return Response(status_code=403)
        return render_server(s, f)

    def launch_form(request, f):
        """Validated pieces of the form for a launch: (plan, values, size, error)."""
        pl, gpu, size, bmax, defaults, vals, perr, est = estimate({**f, "plan": "1"})   # for a cross-validation the problems of pl are those of its folds
        if not gpu.get("ok") or not size:
            return None, None, None, f"{gpu.get('name', 'This GPU')} cannot train. {gpu.get('reason', '')}".strip()
        if f.get("model") not in gpu["trains"]:
            return None, None, None, "Choose the model to train."
        bad = pl["problems"] + list(perr.values())
        if bad:
            return None, None, None, " ".join(bad[:3])
        return pl, {k: vals[k] for k in vals if k in training_jobs.FLAGS}, f["model"], ""

    @app.post("/admin/training/launch", include_in_schema=False)
    async def training_launch(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        f["plan"] = "1"
        pl, vals, size, err = launch_form(request, f)
        if err:
            return server_page(s, 400, form=f, err=err)
        mode, when = f.get("mode"), None
        if mode == "schedule":
            raw = (f.get("when") or "").strip()
            try:
                local = datetime.strptime(raw, "%Y-%m-%dT%H:%M").astimezone()
            except ValueError:
                return server_page(s, 400, form=f, err="Choose the day and time to start.")
            if local <= datetime.now().astimezone():
                return server_page(s, 400, form=f, err="That time has already passed: choose a later day and time in Schedule training.")
            if local > datetime.now().astimezone() + timedelta(days=30):
                return server_page(s, 400, form=f, err="Choose a time within the next 30 days.")
            when = local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elif mode != "now":
            return server_page(s, 400, form=f, err="Choose Train now or Schedule training.")
        busy = lambda w: w.startswith(("Another training", "The GPU is in use"))   # the reason is already shown under the buttons
        if mode == "now":
            why = trainer.can_start(gpu_info(f.get("gpu")).get("id"))
            if why:
                return server_page(s, 400, form=f, err="" if busy(why) else why)
        keep = {k: v for k, v in f.items() if k.startswith(("role_", "p_")) or k in ("plan", "model", "gpu")}
        keep["snap"] = "1"   # the photos added now are the ones this training uses, even if more are added later
        keep.update({"inc_" + pid: "1" for pid in store.added_set()})
        if f.get("kind") == "cv":
            folds, problems = plan.cv_folds(settings, store, tcfg, f)
            if problems:
                return server_page(s, 400, form=f, err=" ".join(problems[:3]))
            with trainer.lock:   # the watcher must not see half of the folds
                ids, err = trainer.create_cv(s["user"], size, vals, folds, keep, when)
                why = trainer.launch(ids[0]) if (ids and mode == "now") else ""
            if err:
                return server_page(s, 400, form=f, err=err)
            log.add(s["user"], ip_of(request), f"cross_validation_{'started' if mode == 'now' else 'scheduled'}:jobs {ids[0]}-{ids[-1]}" + (f":{when}" if when else ""))
            if mode == "now":
                return server_page(s, 400 if why else 200, form=f, err="" if busy(why) else why, msg="" if why else f"Cross-validation started: {len(ids)} trainings, one after another.")
            return server_page(s, form=f, msg=f"Cross-validation of {len(ids)} trainings scheduled for {f.get('when').replace('T', ' ')}.")
        jid = jobs.create(s["user"], size, vals, keep, when)
        if mode == "now":
            why = trainer.launch(jid)
            log.add(s["user"], ip_of(request), f"training_started:job {jid}")
            return server_page(s, 400 if why else 200, form=f, err="" if busy(why) else why, msg="" if why else f"Training {jid} started.")
        log.add(s["user"], ip_of(request), f"training_scheduled:job {jid}:{when}")
        return server_page(s, form=f, msg=f"Training {jid} scheduled for {f.get('when').replace('T', ' ')}.")

    @app.post("/admin/training/retry", include_in_schema=False)   # "Retry" in the window of a failed or cancelled training or cross-validation
    async def training_retry(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        try:
            jid = int(f.get("job", "0"))
        except ValueError:
            jid = 0
        job = jobs.get(jid)
        if job is None:
            return server_page(s, 400, err="Unknown training.")
        why = trainer.can_start(gpu_info(job["form"].get("gpu")).get("id"))
        if why:
            return server_page(s, 400, err=f"Retry is not possible at the moment: {why}")
        ids, err = trainer.retry(s["user"], jid)
        if err:
            return server_page(s, 400, err=err)
        why = trainer.launch(ids[0])
        cv = bool(job["form"].get("cv_group"))
        log.add(s["user"], ip_of(request), f"{'cross_validation' if cv else 'training'}_retried:job {jid}:new {ids[0]}" + (f"-{ids[-1]}" if len(ids) > 1 else ""))
        return server_page(s, 400 if why else 200, err=why, msg="" if why else (f"Cross-validation started again: {len(ids)} trainings, one after another." if cv else f"Training {ids[0]} started again."))

    @app.post("/admin/training/cancel", include_in_schema=False)
    async def training_cancel(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        try:
            jid = int(f.get("job", "0"))
        except ValueError:
            jid = 0
        job = jobs.get(jid)
        cv = bool(job and job["form"].get("cv_group"))
        why = trainer.cancel(jid)
        if not why:
            log.add(s["user"], ip_of(request), f"{'cross_validation' if cv else 'training'}_cancelled:job {jid}")
        return server_page(s, 400 if why else 200, err=why, msg="" if why else ("The cross-validation is being stopped." if cv else f"Training {jid} is being stopped."))

    @app.get("/admin/part/trainjob/{jid}", include_in_schema=False)   # the window of a training
    def part_trainjob(jid: int, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        d = job_detail(jid)
        if d is None:
            return HTMLResponse("", headers=hdr)
        return HTMLResponse(penv.get_template("_trainjob.html").render(**d, csrf=s["csrf"]), headers=hdr)

    def cv_time_left(members):
        """Text with the time left of an open cross-validation, or "" """
        waiting = [m for m in members if m["status"] in ("queued", "scheduled")]
        run = next((m for m in members if m["status"] == "running"), None)
        if run is None:
            return ""
        pr = trainer.progress(run)
        if not pr["remaining"] or not pr["epoch"]:
            return ""
        took = []
        for m in members:
            if m["status"] == "finished":
                res = training_jobs.read_results(trainer.run_dir(m["id"], m["size"]) / "results.csv")
                if res:
                    took.append(res[-1][1])
        each = sum(took) / len(took) if took else pr["elapsed"] / pr["epoch"] * pr["total"]
        return fmt_duration(pr["remaining"] + each * len(waiting))

    @app.get("/admin/part/cv/{jid}", include_in_schema=False)   # the window of a cross-validation
    def part_cv(jid: int, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        job = jobs.get(jid) if jid else None
        if job is None or not job["form"].get("cv_group"):
            return HTMLResponse("", headers=hdr)
        members = jobs.cv_jobs(job["form"]["cv_group"])
        c = training_jobs.cv_summary(members)
        changed = [f"{k} {c['params'][k]}" for k in DEFAULTS if k in c["params"] and c["params"][k] != DEFAULTS[k] and k not in ("epochs", "batch", "imgsz")]
        c["left"] = cv_time_left(members)
        return HTMLResponse(penv.get_template("_cv.html").render(c=c, changed=changed, csrf=s["csrf"]), headers=hdr)

    @app.get("/admin/part/run/{rid}", include_in_schema=False)   # the window of a run (HTMX): its numbers, gates, parameters and approval
    def part_run(rid: int, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        r = store.run(rid) if rid else None
        if r is None:
            return HTMLResponse("", headers=hdr)
        return HTMLResponse(penv.get_template("_run.html").render(r=r, gate=gates(store, r), recipe=RECIPE, csrf=s["csrf"], deleted=r["version"] in store.deleted_versions(), job=(r["tag"] or "").startswith("server job "), stations=next((m["stations"] for m in models_table(settings, store) if m["version"] == r["version"]), []) if r["version"] else []), headers=hdr)

    @app.get("/admin/part/perf/{version}", include_in_schema=False)   # the window of the performance of one model version, from the operators' answers
    def part_perf(version: str, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        sm = next((x for x in model_performance(settings) if x["version"] == version), None) if VERSION_RE.match(version) else None
        if sm is None:
            return HTMLResponse("", headers=hdr)
        return HTMLResponse(penv.get_template("_perf.html").render(p=sm, cases=perf_cases(settings, version)), headers=hdr)

    @app.get("/admin/training/poolimage/{pid}", include_in_schema=False)   # a photo of the training pool with the labels that go to training drawn on it
    def pool_image(pid: str, request: Request):
        if session_of(request, touch=False) is None:
            return Response(status_code=401)
        from fada_server import samples_page
        data = samples_page.annotated_jpeg(settings, pid, root="training_pool") if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", pid) else None
        if data is None:
            return Response(status_code=404, headers={"Cache-Control": "no-store"})
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"})

    @app.get("/admin/part/poolphoto/{pid}", include_in_schema=False)   # HTMX: the window of a photo of the training pool
    def part_poolphoto(pid: str, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        from fada_server import samples_page
        p = next((x for x in plan.pool_photos(settings) if x["id"] == pid), None) if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", pid) else None
        if p is None:
            return HTMLResponse("", headers=hdr)
        return HTMLResponse(penv.get_template("_poolphoto.html").render(p=p, csrf=s["csrf"], running=bool(trainer.running()), legend=samples_page.legend(settings, pid, "training_pool")), headers=hdr)

    @app.get("/admin/part/runlog/{rid}", include_in_schema=False)   # the log of the training that made a run (only runs trained on this server have one)
    def part_runlog(rid: int, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        r = next((x for x in runs_view() if x["id"] == rid), None) if rid else None
        if r is None:
            return HTMLResponse("", headers=hdr)
        f = trainer.dir / str(r["job"]) / "log.txt" if r["job"] else settings.data_dir / "run_logs" / f"{rid}.txt"   # a training of this server, or a log file put next to a run registered by hand
        lines = training_jobs.log_view(f)
        return HTMLResponse(penv.get_template("_runlog.html").render(r=r, lines=lines, has_log=f.exists()), headers=hdr)

    @app.post("/admin/models/log", include_in_schema=False)   # a training made elsewhere: everything is read from its log
    async def add_log(request: Request):
        form = await request_form(request, max_mb)
        if form is None:
            return RedirectResponse("/admin/login", status_code=303)
        s, f, files, deny = form
        if deny:
            return deny
        tag, val_set = (f.get("tag") or "").strip(), (f.get("val_set") or "").strip()
        lg, w = files.get("log"), files.get("weights")
        keep = {"tag": tag, "val_set": val_set}
        err, info = "", None
        if not tag or not TEXT_RE.match(tag) or not TEXT_RE.match(val_set):
            err = "Name and validation set: only letters, digits and ' . _ : / ( ) + , -' (the name is required)."
        elif lg is None or not lg["data"]:
            err = "Choose the training log (the text the training printed)."
        elif len(lg["data"]) > 30 * 2 ** 20:
            err = "The log is too big (at most 30 MB)."
        elif w is not None and (not w["name"].lower().endswith(".pt") or not w["data"].startswith(b"PK")):
            err = "The weights, when given, are a PyTorch file (best.pt)."
        if not err:
            info, err = parse_train_log(lg["data"].decode("utf-8", "replace"), classes)
        if err:
            return models_page(s, 400, err_log=err, form_log=keep)
        folder, sha, nbytes = "", "", 0
        if w is not None:
            folder = "training_runs/" + secrets.token_hex(8)
            d = settings.data_dir / folder
            d.mkdir(parents=True, exist_ok=True)
            (d / "best.pt").write_bytes(w["data"])
            folder, sha, nbytes = folder + "/best.pt", sha256_file(d / "best.pt"), len(w["data"])
        metrics = {"map50": info["map50"], "lamp_recall": None, "lamp_fp": None, "map50_95": info["map50_95"]}
        note = f"read from a training log ({info['epochs']} epochs" + (f", {info['gpu']}" if info["gpu"] else "") + "); lamp recall not measured"
        rid = store.add_run(s["user"], info["size"], tag, val_set, info["params"], metrics, info["per_class"], note, folder, sha, nbytes)
        (settings.data_dir / "run_logs").mkdir(parents=True, exist_ok=True)
        (settings.data_dir / "run_logs" / f"{rid}.txt").write_bytes(lg["data"])
        if info["tflops"] and info["photos"] and info["seconds_epoch"]:
            amp = info["params"].get("amp")
            store.add_speed(info["gpu"], info["tflops"], info["size"], info["photos"], info["seconds_epoch"], f"log of run {rid}", info["val_photos"],
                            precision=None if amp is None else ("amp" if amp else "fp32"), batch=info["params"].get("batch"), imgsz=info["params"].get("imgsz", 640))
        log.add(s["user"], ip_of(request), f"training_log_added:run {rid}")
        return models_page(s, msg_log=f"Run {rid} added from the log: mask mAP50 {info['map50']:.3f}, {len(info['per_class'])} classes" + ("" if w else ". No weights: it cannot be approved") + ".")

    # ---- GPU reserved for SAM (CVAT): shown in Edit profile
    installer = sam_install.Installer(settings.data_dir, (settings.admin or {}).get("cvat"))
    app.state.sam_installer = installer   # the tests wait for it

    def sam_view(s, msg="", err=""):
        gid, gname = store.sam_gpu()
        model, when = store.sam_model()
        inst = installer.status() if model else {"state": "none"}
        if model and inst["state"] in ("done", "failed") and not inst.get("logged"):   # the end of an installation is written once in the admin log
            log.add("system", "-", "sam_install_done" if inst["state"] == "done" else "sam_install_failed")
            installer.mark_logged()
        if model and inst["state"] == "done" and not msg and not err:
            return Response("")   # configured and installed: the card is gone from Edit profile
        gpus = [g for g in _gpu_all() if g["kind"] == "nvidia" and str(g["id"]).startswith("GPU-")]
        for x in gpus:
            x["nofit"] = hw_estimate.sam_nofit(x.get("tflops"), x.get("gb")) if x.get("gb") else ""   # the models that do not fit in this GPU: blocked in the list
        others = [x for x in _gpu_all() if x["kind"] != "nvidia"]   # for example the integrated Radeon Vega: shown, but SAM cannot use it
        cpu = hw_estimate.cpu_info()
        g = next((x for x in gpus if x["id"] == gid), None)
        gfl = hw_estimate.gflops_now()
        if gfl is None and not trainer.running():
            hw_estimate.measure_async()   # not while a training runs: it would steal CPU from it and read low
        cpu_est = hw_estimate.sam_seconds_cpu(cpu["cores"], cpu["ghz"], gfl) or {}
        for x in gpus:
            x["est"] = ",".join(f"{m}:{v}" for m, v in (hw_estimate.sam_seconds_gpu(x.get("tflops"), x.get("gb")) or {}).items() if v is not None)
        est = (hw_estimate.sam_seconds_gpu(g.get("tflops"), g.get("gb")) if g else cpu_est if gid == "" else None) or {}
        return HTMLResponse(penv.get_template("_samgpu.html").render(csrf=s["csrf"], gpus=gpus, others=others, gflops=gfl, cpu_estr=",".join(f"{m}:{v}" for m, v in cpu_est.items()), current=gid, current_name=gname, msg=msg, err=err, cpu=cpu, sam_names=hw_estimate.SAM_NAMES,
                                                                      model=model, model_when=when, seconds=est.get(model) if model else None, inst=inst, tail=installer.log_tail() if model else []),
                            headers={"Content-Security-Policy": CSP})

    def start_install(s, request, model, gpu):
        """Starts the installation; returns an error text or ''."""
        if trainer.running():
            return "A training is running: install SAM when it ends (the installation would slow the training down)."
        try:
            installer.start(model, gpu)
        except sam_install.InstallError as e:
            return str(e)
        log.add(s["user"], ip_of(request), f"sam_install_started:{model}:{'gpu' if gpu else 'cpu'}")
        return ""

    # ---- base dataset: import of a .zip in YOLO format (Edit profile, root only) ----
    base_max_mb = int(cfg.get("max_dataset_mb") or 2048)

    def base_view(s, msg="", err="", warns=()):
        return HTMLResponse(penv.get_template("_basedata.html").render(info=base_import.describe(settings, tcfg), csrf=s["csrf"], msg=msg, err=err,
                                                                        warns=list(warns), max_mb=base_max_mb), headers=hdr)

    def same_site(r):   # as the other forms: a browser always sends Origin on a cross-site POST
        o = r.headers.get("origin")
        return o is None or o.split("://", 1)[-1] == r.headers.get("host")

    @app.get("/admin/part/basedata", include_in_schema=False)
    def part_basedata(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return base_view(s) if is_root(settings, s["user"]) else Response("")

    @app.post("/admin/basedata/import", include_in_schema=False)
    async def basedata_import(request: Request):
        from starlette.concurrency import run_in_threadpool
        s = session_of(request)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        user, ip = s["user"], ip_of(request)
        if not same_site(request):
            return Response("request refused", status_code=403)
        if not is_root(settings, user):
            log.add(user, ip, "user_action_blocked")
            return Response("Only a root can change this.", status_code=403)
        if int(request.headers.get("content-length") or 0) > (base_max_mb + 5) * 2 ** 20:
            return base_view(s, err=f"The file is larger than {base_max_mb} MB.")
        form = await request.form(max_files=1, max_fields=10)   # the file goes to a temporary file, not to memory
        tmp = settings.data_dir / f"base_upload_{secrets.token_hex(4)}.zip"
        try:
            f = {k: v for k, v in form.items() if isinstance(v, str)}
            if not hmac.compare_digest(f.get("csrf", ""), s["csrf"]):
                return Response("request refused", status_code=403)
            err = password_ok(request, s, f, "base_dataset")
            if err:
                return base_view(s, err=err)
            up = form.get("file")
            if up is None or isinstance(up, str) or not up.filename:
                return base_view(s, err="Choose a .zip file.")
            if not up.filename.lower().endswith(".zip"):
                return base_view(s, err="The file must be a .zip.")
            if any(j["status"] in ("running", "queued", "scheduled") for j in jobs.jobs(training_jobs.LOOK_BACK)):
                return base_view(s, err="A training is running, waiting or scheduled: the base dataset cannot change now. Wait for it or cancel it.")
            if plan.base_paths(settings, tcfg)[2] == "imported" and not f.get("replace"):
                return base_view(s, err="There is already an imported base dataset. Tick \"Replace\" to change it.")
            settings.data_dir.mkdir(parents=True, exist_ok=True)

            def save():
                with open(tmp, "wb") as out:
                    shutil.copyfileobj(up.file, out, 2 ** 20)
            await run_in_threadpool(save)
            summary, warns = await run_in_threadpool(base_import.check_zip, tmp, classes, base_max_mb * 4)
            free = shutil.disk_usage(settings.data_dir).free
            need = summary["bytes"] + 500 * 2 ** 20
            if free < need:
                return base_view(s, err=f"Not enough disk space: the dataset needs {need / 2 ** 30:.1f} GB, {free / 2 ** 30:.1f} GB are free.")
            await run_in_threadpool(base_import.install_zip, tmp, settings.data_dir, summary)
        except ValueError as e:
            log.add(user, ip, "base_dataset_import_failed")
            return base_view(s, err=str(e))
        except (OSError, zipfile.BadZipFile) as e:   # disk full, a damaged entry: say it in the card (HTMX does not show a 500)
            log.add(user, ip, "base_dataset_import_failed")
            return base_view(s, err=f"The import failed: {e}")
        finally:
            tmp.unlink(missing_ok=True)
            await form.close()
        log.add(user, ip, f"base_dataset_imported:{summary['photos']} photos")
        return base_view(s, msg=f"Base dataset imported: {summary['photos']} photos of {len(summary['displays'])} FPD(s).", warns=warns)

    @app.get("/admin/part/samgpu", include_in_schema=False)
    def part_samgpu(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return sam_view(s) if is_root(settings, s["user"]) else Response("")

    @app.post("/admin/samgpu", include_in_schema=False)
    async def samgpu_save(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        if not is_root(settings, s["user"]):
            log.add(s["user"], ip_of(request), "user_action_blocked")
            return Response("Only a root can change this.", status_code=403)
        err = password_ok(request, s, f, "sam_gpu")
        if err:
            return sam_view(s, err=err)
        if store.sam_model()[0]:   # chosen once: after that only the developer can change the hardware or the model
            return sam_view(s, err="SAM is already configured. Only the developer can change the hardware or the model.")
        want = f.get("gpu", "")
        g = next((x for x in _gpu_all() if x["id"] == want and x["kind"] == "nvidia"), None) if want else None
        if want and g is None:
            return sam_view(s, err="Unknown GPU.")
        model = f.get("model", "")
        if model not in hw_estimate.SAM_NAMES:
            return sam_view(s, err="Choose the SAM model.")
        if g and hw_estimate.sam_seconds_gpu(g.get("tflops"), g.get("gb")) and hw_estimate.sam_seconds_gpu(g.get("tflops"), g.get("gb"))[model] is None:
            return sam_view(s, err=f"{hw_estimate.SAM_NAMES[model]} probably does not fit in the memory of {g['name']}.")
        if want:
            busy = next((j for j in jobs.jobs(training_jobs.LOOK_BACK) if j["status"] == "running" and (j["run"].get("gpu_id") or None) == want), None)
            if busy:
                return sam_view(s, err=f"Training {busy['id']} is running on this GPU: wait until it ends.")
            others = [x for x in _gpu_all() if x["kind"] == "nvidia" and x["ok"] and x["id"] != want]
            if not others and any(x["ok"] for x in _gpu_all()):
                return sam_view(s, err="This is the only GPU that can train: reserving it would leave the server with no GPU for training.")
        try:   # the one-time choice is only recorded when the installation can really start
            installer.preflight()
        except sam_install.InstallError as e:
            return sam_view(s, err=str(e))
        if trainer.running():
            return sam_view(s, err="A training is running: install SAM when it ends (the installation would slow the training down).")
        store.set_sam_model(s["user"], model)
        log.add(s["user"], ip_of(request), "sam_model_set:" + model)
        store.set_sam_gpu(s["user"], want, g["name"] if g else "")
        _reserved["id"] = want
        log.add(s["user"], ip_of(request), "sam_gpu_set:" + (g["name"] if g else "cpu"))
        bad = start_install(s, request, model, want)
        if bad:
            return sam_view(s, err="Saved, but the installation did not start: " + bad)
        return sam_view(s, msg="Saved. Installing SAM in CVAT...")

    @app.post("/admin/saminstall", include_in_schema=False)
    async def saminstall_retry(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        if not is_root(settings, s["user"]):
            log.add(s["user"], ip_of(request), "user_action_blocked")
            return Response("Only a root can change this.", status_code=403)
        err = password_ok(request, s, f, "sam_install")
        if err:
            return sam_view(s, err=err)
        model, _w = store.sam_model()
        if not model or installer.status()["state"] in ("running", "done"):
            return sam_view(s, err="There is nothing to install.")
        bad = start_install(s, request, model, store.sam_gpu()[0])
        return sam_view(s, err=bad) if bad else sam_view(s, msg="Installing SAM in CVAT...")

    # ---- CVAT: status, start and installation (Edit profile -> CVAT token card)
    cvat_cfg = (settings.admin or {}).get("cvat") or {}
    cvat_setup_obj = cvat_setup.Setup(settings.data_dir, cvat_cfg)
    app.state.cvat_setup = cvat_setup_obj   # the tests wait for it

    def cvat_view(s, msg="", err=""):
        inst = cvat_setup_obj.status()
        if inst["state"] in ("done", "failed") and not inst.get("logged"):   # the end is written once in the admin log
            log.add("system", "-", "cvat_setup_done" if inst["state"] == "done" else "cvat_setup_failed")
            cvat_setup_obj.mark_logged()
        creds = cvat_setup_obj.credentials() if inst["state"] == "done" and is_root(settings, s["user"]) else None
        state, version = cvat_setup.probe(cvat_cfg)
        local = cvat_setup.local_state(cvat_cfg) if state != "running" and inst["state"] != "running" else ""
        problem = cvat_setup.docker_problem() if local and is_root(settings, s["user"]) else None
        return HTMLResponse(penv.get_template("_cvatsetup.html").render(csrf=s["csrf"], inst=inst, state=state, version=version, local=local, problem=problem, msg=msg, err=err, creds=creds,
                                                                        tail=cvat_setup_obj.log_tail() if inst["state"] != "none" else [], link=cvat_setup.link_url(cvat_cfg), api=cvat_setup.api_url(cvat_cfg),
                                                                        folder=str(cvat_setup.cvat_dir(cvat_cfg)), tag=cvat_setup.CVAT_TAG, min_free=cvat_setup.MIN_FREE_GB, is_root=is_root(settings, s["user"])),
                            headers={"Content-Security-Policy": CSP})

    @app.get("/admin/part/cvatsetup", include_in_schema=False)
    def part_cvatsetup(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return cvat_view(s)

    @app.post("/admin/cvat/setup", include_in_schema=False)
    async def cvat_setup_start(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        if not is_root(settings, s["user"]):
            log.add(s["user"], ip_of(request), "user_action_blocked")
            return Response("Only a root can change this.", status_code=403)
        err = password_ok(request, s, f, "cvat_setup")
        if err:
            return cvat_view(s, err=err)
        if trainer.running():
            return cvat_view(s, err="A training is running: do this when it ends (it would slow the training down).")
        try:
            cvat_setup_obj.start()
        except sam_install.InstallError as e:
            return cvat_view(s, err=str(e))
        log.add(s["user"], ip_of(request), "cvat_setup_started")
        return cvat_view(s, msg="Started.")

    @app.post("/admin/models/delete", include_in_schema=False)
    async def model_delete(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        version = f.get("version", "")
        m = next((x for x in models_table(settings, store) if x["version"] == version and f.get("size", x["size_class"]) == x["size_class"]), None)
        if m is None:
            return models_page(s, 400, err_appr="Unknown model.")
        if m["why_keep"]:
            return models_page(s, 400, err_appr=f"{version} cannot be deleted: {m['why_keep']}")
        err = password_ok(request, s, f, "model_delete")
        if err:
            return models_page(s, 429 if err.startswith("Too many") else 400, err_appr=err)
        r = next((x for x in store.runs() if x["version"] == version), None)
        folder = settings.data_dir / "model_store" / m["dir"]
        sha = m["sha256"]
        (folder / MODEL_FILE).unlink(missing_ok=True)   # only the weights
        if r and r["weights"]:
            (settings.data_dir / r["weights"]).unlink(missing_ok=True)
        store.add_deleted(s["user"], version, r["id"] if r else None, m["bytes"], sha)
        log.add(s["user"], ip_of(request), f"model_weights_deleted:{version}")
        return models_page(s, 200, msg_appr=f"Weights of {version} deleted ({m['bytes'] / 1048576:.1f} MB freed). The run and its numbers stay in the list.")

    @app.get("/admin/part/trainlog/{jid}", include_in_schema=False)   # the log window of a training (HTMX, every 2 s while it runs)
    def part_trainlog(jid: int, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        job = jobs.get(jid) if jid else None
        if job is None:
            return HTMLResponse("", headers=hdr)
        job["progress"] = trainer.progress(job) if job["status"] == "running" else None
        return HTMLResponse(penv.get_template("_trainlog.html").render(j=job, lines=training_jobs.log_view(trainer.dir / str(jid) / "log.txt"), when=job["when"] if job.get("when") else ""), headers=hdr)

    @app.get("/admin/part/trainjobs", include_in_schema=False)
    def part_trainjobs(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return HTMLResponse(penv.get_template("_trainjobs.html").render(jv=jobs_view(), csrf=s["csrf"]), headers=hdr)

    async def pool_change(request, action):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        trained = store.trained_set()
        pool = [p for p in plan.pool_photos(settings) if p["id"] not in trained]   # the photos a training already used are data of their display, not new photos
        known = {p["id"] for p in pool}
        if f.get("all") == "1":   # "Add all" / "Remove all"
            added = store.added_set()
            ids = [p["id"] for p in pool if (p["id"] not in added) == (action == "add")]
        else:
            ids = [k[4:] for k, v in f.items() if k.startswith("sel_") and v and k[4:] in known]
        if not ids:
            return train_page(s, 400, form=f, err="Tick at least one photo." if f.get("all") != "1" else f"There is no photo to {'add' if action == 'add' else 'remove'}.")
        store.set_added(ids, s["user"], action)
        log.add(s["user"], ip_of(request), f"training_photos_{action}:{len(ids)}")
        f = {k: v for k, v in f.items() if not k.startswith("sel_")}
        return train_page(s, form=f, msg=f"{len(ids)} photo{'s' if len(ids) != 1 else ''} {'added to' if action == 'add' else 'removed from'} the next training.")

    @app.post("/admin/training/add", include_in_schema=False)
    async def training_add(request: Request):
        return await pool_change(request, "add")

    @app.post("/admin/training/remove", include_in_schema=False)
    async def training_remove(request: Request):
        return await pool_change(request, "remove")

    @app.post("/admin/training/return", include_in_schema=False)   # a photo of the training pool goes back to the review
    async def training_return(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        from fada_server import samples_page
        sid = f.get("sample", "")
        if trainer.running() or trainer.cv_open():   # the running training reads its photos from the pool at every epoch
            return train_page(s, 400, form={}, err="A training is running: wait until it finishes before sending a photo back to review.")
        ex = samples_page.ExportStore(settings.data_dir / "samples.db")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", sid) or sid not in {p["id"] for p in plan.pool_photos(settings)} or sid not in ex.training():
            return train_page(s, 400, form={}, err="This photo is not in the training pool.")
        samples_page.remove_from_pool(settings, sid)
        ex.return_to_review(sid, s["user"])
        store.set_added([sid], s["user"], "remove")
        log.add(s["user"], ip_of(request), f"training_return:{sid}")
        return RedirectResponse(f"/admin/samples?open={sid}", status_code=303)

    @app.post("/admin/training/confirm", include_in_schema=False)
    async def training_confirm(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        f["plan"] = "1"
        if f.get("kind") == "cv":
            return train_page(s, 400, form=f, err="Confirm is only for a single training: a cross-validation uses the table as it is.")
        pl = plan.build_plan(settings, store, tcfg, f)
        if pl["problems"]:
            return train_page(s, 400, form=f, err=" ".join(pl["problems"][:3]))
        store.confirm_roles({r["display"]: r["role"] for r in pl["rows"]}, s["user"])
        c = pl["count"]
        log.add(s["user"], ip_of(request), "training_data_confirmed")
        return train_page(s, form=f, msg=f"Data confirmed: Train {c['train']['photos']} photos, Validation {c['validation']['photos']}, Test {c['test']['photos']}.")

    @app.post("/admin/training/mode", include_in_schema=False)
    async def training_mode(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        f["plan"] = "1"
        return train_page(s, form=f)

    @app.post("/admin/training/plan", include_in_schema=False)
    async def training_plan(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        f["plan"] = "1"
        pl, gpu, size, bmax, defaults, vals, perr, est = estimate(f)
        bad = pl["problems"] + list(perr.values())
        return server_page(s, 400 if bad else 200, form=f, err=" ".join(bad[:3]) if bad else "", msg="" if bad else "Plan checked.")

    @app.get("/admin/training/run/{rid}", include_in_schema=False)
    def run_get(rid: int, request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return run_page(s, rid)

    @app.post("/admin/training/register", include_in_schema=False)
    async def register(request: Request):
        form = await request_form(request, max_mb)   # multipart: weights + small files
        if form is None:
            return RedirectResponse("/admin/login", status_code=303)
        s, f, files, deny = form
        if deny:
            return deny
        err = ""
        size, tag, val_set, note = f.get("size", ""), (f.get("tag") or "").strip(), (f.get("val_set") or "").strip(), (f.get("note") or "").strip()
        map50, lamp = _num(f.get("map50")), _num(f.get("lamp_recall"))
        w = files.get("weights")
        if size not in SIZES:
            err = "Choose the model (s or x)."
        elif not TEXT_RE.match(tag) or not TEXT_RE.match(val_set) or len(note) > 200 or any(ord(c) < 32 for c in note):
            err = "Name, validation set and note: only letters, digits and ' . _ : / ( ) + , -' (note up to 200 characters)."
        elif not val_set:
            err = "Say which validation set the numbers were measured on (the gates only compare numbers of the same set)."
        elif map50 is None or lamp is None:
            err = "mAP50 and lamp recall are numbers between 0 and 1 (for example 0.62)."
        elif w is None or not w["name"].lower().endswith(".pt") or not w["data"].startswith(b"PK"):
            err = "Choose the weights file (best.pt, a PyTorch file)."
        elif any(len(files[k]["data"]) > 2 ** 20 for k in ("args", "per_class") if files.get(k)):
            err = "The args.yaml and the per-class CSV are small files (at most 1 MB)."
        if not err:
            params = {}
            if files.get("args"):
                params = parse_args_yaml(files["args"]["data"].decode("utf-8", "replace"))
                if params is None:
                    err = "The args.yaml file could not be read."
            per = []
            if not err and files.get("per_class"):
                per = parse_per_class(files["per_class"]["data"].decode("utf-8", "replace"), classes)
                if per is None:
                    err = "The per-class CSV needs the columns cls, n_gt, AP50 and the class names of classes.yaml."
        keep = {k: f.get(k, "") for k in ("size", "tag", "val_set", "map50", "lamp_recall", "lamp_fp", "map50_95", "note", "gpu", "tflops", "sec_epoch", "photos")}
        spd = [f.get(k, "").strip() for k in ("gpu", "tflops", "sec_epoch", "photos")]
        speed = None
        if not err and any(spd):   # the speed of the training (optional, all four together): it improves the time estimates
            tf, sec, ph = _num(spd[1], 0.1, 500), _num(spd[2], 1, 10 ** 5), _num(spd[3], 1, 10 ** 5)
            if not spd[0] or not TEXT_RE.match(spd[0]) or None in (tf, sec, ph):
                err = "Speed (optional): fill in the GPU name, its TFLOPS, the seconds per epoch and the number of training photos, or leave all four empty."
            else:
                speed = (spd[0], tf, size, int(ph), sec)
        if err:
            return models_page(s, 400, err_reg=err, form=keep)
        metrics = {"map50": map50, "lamp_recall": lamp, "lamp_fp": _num(f.get("lamp_fp"), 0, 100), "map50_95": _num(f.get("map50_95"))}
        folder = "training_runs/" + secrets.token_hex(8)
        d = settings.data_dir / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "best.pt").write_bytes(w["data"])
        rid = store.add_run(s["user"], size, tag, val_set, params, metrics, per, note, folder + "/best.pt", sha256_file(d / "best.pt"), len(w["data"]))
        if speed:
            store.add_speed(*speed, f"registered with run {rid}")
        log.add(s["user"], ip_of(request), f"training_registered:run {rid}")
        return models_page(s, msg_reg=f"Training run {rid} registered.")

    @app.post("/admin/training/approve", include_in_schema=False)
    async def approve(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        try:
            rid = int(f.get("run", "0"))
        except ValueError:
            rid = 0
        back = f.get("back") == "run"
        show = (lambda st, **c: run_page(s, rid, st, **c)) if back else (lambda st, **c: models_page(s, st, **c))
        r = store.run(rid)
        if r is None:
            return show(400, err_appr="Unknown training run.")
        g = gates(store, r)
        override = f.get("override") == "1"
        reason = " ".join((f.get("reason") or "").split())
        if override:
            if not g["can_override"]:
                return show(400, err_appr="This run cannot be approved without the gates." + (f" {g['why']}" if g["why"] else ""))
            if not REASON_RE.match(reason):
                return show(400, err_appr="Say why you approve it anyway (5 to 200 characters).")
        elif not g["can_approve"]:
            return show(400, err_appr=g["why"])
        err = password_ok(request, s, f, "training_approve_anyway" if override else "training_approve")
        if err:
            return show(429 if err.startswith("Too many") else 400, err_appr=err)
        version = f"w{datetime.now().isocalendar()[1]}-r{rid}"
        src = settings.data_dir / (r["weights"] or "missing")
        dst = settings.data_dir / "model_store" / version
        if not VERSION_RE.match(version) or dst.exists() or not src.exists():
            return show(400, err_appr="The model store already has this version, or the weights file is missing.")
        dst.mkdir(parents=True)
        shutil.copy2(src, dst / MODEL_FILE)
        (dst / "model.yaml").write_text(yaml.safe_dump({"name": SIZES[r["size"]], "version": version, "size": r["size"], "map50": r["metrics"].get("map50"), "sha256": sha256_file(dst / MODEL_FILE), "bytes": (dst / MODEL_FILE).stat().st_size} | ({"approved_without_gates": reason} if override else {})))
        store.approve(rid, s["user"], version, reason if override else "")
        log.add(s["user"], ip_of(request), f"training_approved{'_anyway' if override else ''}:run {rid}:{version}")
        return show(200, msg_appr=f"Run {rid} approved as {version}" + (" without the gates (the reason is recorded)" if override else "") + ". It is in the model store: send it to the stations from the Stations page.")

    @app.get("/admin/models", include_in_schema=False)
    def models_get(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return models_page(s)
