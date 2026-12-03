"""Try the admin login in a browser, without models, camera or real data: python server/tools/try_admin.py"""
import base64
import json
import os
import random
import secrets
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
import warnings

warnings.filterwarnings("ignore")   # the demo prints only the passwords
import uvicorn

from fada_server import admin
from fada_server.central import create_app
from fada_common.settings import load_settings
from try_errors import FakeDetector

d = Path(tempfile.mkdtemp())
if "--real-training" in sys.argv:
    TRAINING = {}
else:
    import shutil
    real = Path(__file__).resolve().parent.parent.parent
    pipe = d / "pipeline"; data = pipe / "dataset"
    (data / "images" / "train").mkdir(parents=True, exist_ok=True); (data / "labels" / "train").mkdir(parents=True, exist_ok=True)
    rows = [(f"demo_{k}_{i}.jpg", f"D{k}") for k in range(1, 6) for i in range(1, 7)]   # five invented displays
    for name, _ in rows:
        (data / "images" / "train" / name).write_bytes(b"demo"); (data / "labels" / "train" / name.replace(".jpg", ".txt")).write_text("5 0.1 0.1 0.4 0.1 0.4 0.4\n14 0.5 0.5 0.7 0.5 0.7 0.6\n")
    (pipe / "metadata.csv").write_text("image,display_id\n" + "".join(f"{n},{d_}\n" for n, d_ in rows))
    for w in ("yolo26s-seg.pt", "yolo26x-seg.pt"):
        (pipe / w).write_bytes(b"PK")
    TRAINING = {"pipeline_dir": str(pipe), "dataset_dir": str(data), "final_test": "D5", "train_script": str(Path(__file__).resolve().parent / "fake_train.py")}
HELP = d / "help_docs"; HELP.mkdir(parents=True, exist_ok=True)
_here = Path(__file__).resolve().parent.parent
for _src, _title, _desc in ((_here.parent / "API_design_decisions_A1.pdf", "API design decisions", "Why each decision of the API was taken."), (_here / "README_server.md", "Server README", "How to install and run the server."),
                            (_here / "CURL_EXAMPLES.md", "curl examples", "One request per route of the API."), (_here / "openapi.yaml", "OpenAPI description", "The API in the OpenAPI format."),
                            (_here / "windows" / "WINDOWS_INSTALL.md", "Install on Windows", "Steps to run the station software on Windows.")):
    if _src.exists():
        shutil.copy(_src, HELP / _src.name)
        (HELP / "index.yaml").open("a").write(f"  {_src.name}:\n    title: {_title}\n    description: {_desc}\n")
if (HELP / "index.yaml").exists():
    (HELP / "index.yaml").write_text("files:\n" + (HELP / "index.yaml").read_text())
_real_help = _here / "help_docs"   # when the real folder already holds documents, the demo shows those instead of the copies above
if any(f.is_file() and f.name != "index.yaml" for f in _real_help.glob("*")):
    HELP = _real_help
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from sam_fakes import make_fake_cvat   # noqa: E402 - the demo never touches Docker: the SAM installation runs a FAKE nuctl (8 s; touch /tmp/fada_demo_sam_fail first to make it fail)
_fk = make_fake_cvat(tempfile.mkdtemp(), Path(tempfile.gettempdir()) / "fada_demo_sam_fail", sleep=8)
s = replace(load_settings(), data_dir=d, stations_file=d / "stations.yaml", camera={"type": "none"}, hands={"enabled": False},
            admin={"enabled": True, "idle_minutes": 10, "max_failures": 3, "lock_minutes": 1, "require_2fa": False, "training_queue": str(d / "training_queue.yaml"), "training": TRAINING, "help_dir": str(HELP), "cvat": {"nuctl": _fk["nuctl"], "dir": _fk["dir"]}})
# The demo data is temporary; the admin accounts are kept in a fixed file
keep = Path(tempfile.gettempdir()) / "fada_demo_admins.yaml"
FIRST = "--first-start" in sys.argv   # no accounts at all
if not FIRST:
    (d / "admins.yaml").symlink_to(keep)
# The demo password and 2FA secret are NOT in the code
keys = Path(tempfile.gettempdir()) / "fada_demo_secrets.json"
saved = json.loads(keys.read_text()) if keys.exists() else {}
password = os.environ.get("FADA_DEMO_PASSWORD") or saved.get("password") or secrets.token_urlsafe(12)
secret = saved.get("secret") or base64.b32encode(secrets.token_bytes(20)).decode()
if saved != {"password": password, "secret": secret}:
    keys.touch(mode=0o600); keys.chmod(0o600); keys.write_text(json.dumps({"password": password, "secret": secret}))
    keep.unlink(missing_ok=True)   # the accounts kept from an earlier start have another password: make them again
if not FIRST and not keep.exists():
    admin.set_admin(d / "admins.yaml", "demo", password)
    admin.set_admin(d / "admins.yaml", "demo2fa", password, True)
    am = admin.load_admins(d / "admins.yaml"); am["demo2fa"]["totp_secret"] = secret; admin.save_admins(d / "admins.yaml", am)
# The demo samples, what was exported to CVAT and the training pool are kept too
keep_samples = Path(tempfile.gettempdir()) / "fada_demo_samples_real"
for sub in ("dataset_log", "training_pool"):
    (keep_samples / sub).mkdir(parents=True, exist_ok=True)
    (d / sub).symlink_to(keep_samples / sub)
(d / "samples.db").symlink_to(keep_samples / "samples.db")
if not FIRST:   # demo (and demo2fa) are normal admins
    if "root" not in admin.load_admins(d / "admins.yaml"):
        admin.set_admin(d / "admins.yaml", "root", password)
    for name, role in (("root", "root"), ("demo", "admin"), ("demo2fa", "admin")):
        admin.set_admin(d / "admins.yaml", name, None, None, role=role)
DEMO_TOKENS = {}


REAL_ROOT = Path(__file__).resolve().parent.parent.parent   # repository root
_POOL = {}


def real_photos():
    """REAL photos of the project dataset with their real polygons, for a more convincing demo: (general, lamps)"""
    if _POOL:
        return _POOL["g"], _POOL["l"]
    import io
    from PIL import Image, ImageOps
    names = list(load_settings().classes)
    lamp_ids = {names.index("backlight_strip"), names.index("led_strip")}

    def load(path, max_px=1280):
        lab = path.parent.parent.parent / "labels" / "train" / (path.stem + ".txt")
        if not path.exists() or not lab.exists():
            return None
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        k = min(1.0, max_px / max(im.size))
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        objs, has_lamp = [], False
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) >= 7 and p[0].isdigit() and int(p[0]) < len(names):
                v = list(map(float, p[1:]))
                objs.append({"class": names[int(p[0])], "polygon": [[round(x * im.width, 1), round(y * im.height, 1)] for x, y in zip(v[0::2], v[1::2])]})
                has_lamp = has_lamp or int(p[0]) in lamp_ids
        b = io.BytesIO(); im.save(b, "JPEG", quality=85)
        return {"jpeg": b.getvalue(), "w": im.width, "h": im.height, "objects": objs, "lamp": has_lamp}

    def listed(fold):
        f = REAL_ROOT / "folds" / fold / "val.txt"
        return [Path(x.strip()) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    g = [x for x in (load(f) for f in listed("D2v5")[:14]) if x]
    l = [x for x in (load(f) for fold in ("D2v5", "D1v5", "D4v5", "D5v5", "D6v5") for f in listed(fold)) if x and x["lamp"]][:10]
    _POOL["g"], _POOL["l"] = g, l
    return g, l


def seed_demo(data_dir):   # fake rows so the dashboard has something to show
    from fada_common.auth import add_station
    from fada_common.trace import TraceStore
    random.seed(3)
    stations = ["posto-01", "posto-02", "posto-03", "posto-04", "posto-05", "posto-06"]   # 6: the lists show 5
    for st in stations:
        DEMO_TOKENS[st] = add_station(data_dir / "stations.yaml", st)
    import hashlib, yaml   # two FAKE models in the model store
    for ver, size in (("demo-1", 40_000), ("demo-2", 60_000)):
        (data_dir / "model_store" / ver).mkdir(parents=True)
        blob = random.randbytes(size); (data_dir / "model_store" / ver / "model.pt").write_bytes(blob)
        (data_dir / "model_store" / ver / "model.yaml").write_text(yaml.safe_dump({"name": "yolo26s-seg", "version": ver, "size": "s", "map50": 0.5, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": size}))
    old_day = time.time() - 30 * 86400   # demo-1 is 30 days old and no station runs it
    os.utime(data_dir / "model_store" / "demo-1" / "model.yaml", (old_day, old_day))
    store = TraceStore(data_dir, 14)
    now = datetime.now(timezone.utc)
    iso = lambda x: x.strftime("%Y-%m-%dT%H:%M:%SZ")
    last_min = {"posto-01": 2, "posto-02": 25, "posto-03": 4, "posto-04": 70, "posto-05": 300}   # minutes since the last request: 01 and 03 online, the others offline
    first_hour = {"posto-01": 0, "posto-02": 1, "posto-03": 0, "posto-04": 2, "posto-05": 3}   # the "display finished" events of a station never come after its last request
    with sqlite3.connect(data_dir / "trace.db") as c:
        for h in range(24):
            for st, rate in zip(first_hour, (2, 1, 1, 1, 1)):
                for _ in range(random.randint(0, rate + 1) if h >= first_hour[st] else 0):
                    c.execute("INSERT INTO display_events(ts, station_id) VALUES(?,?)", (iso(now - timedelta(hours=h, minutes=random.randint(0, 50))), st))
    from io import BytesIO
    from PIL import Image
    buf = BytesIO(); Image.new("RGB", (640, 480), (40, 90, 150)).save(buf, "PNG"); png = buf.getvalue()   # a plain picture, so the hover thumbnails of the Hazard & reports page show something
    ids, haz_ids = [], []
    for st, n in zip(last_min, (30, 20, 28, 25, 6)):
        model = {"name": "yolo26s-seg", "version": "v3-D1w", "size": "s"} if st in ("posto-01", "posto-02", "posto-03") else {"name": "yolo26x-seg", "version": "v3-D4v3", "size": "x"}
        for k in range(n):
            rid = f"demo-{st[-2:]}-{k:02d}"
            ids.append((rid, st))
            haz = st in ("posto-01", "posto-03") and random.random() < 0.08   # a lamp alert
            if haz:
                haz_ids.append((rid, st))
            gen, lamps = real_photos()
            rr = random.Random(1000 + len(ids))   # own random numbers for the photo, so the rest of the demo
            ph = (rr.choice(lamps) if haz else gen[(k + len(ids)) % len(gen)]) if gen and lamps else None   # a REAL photo with its real polygons as "what the model found"
            if ph:
                objs = [{"id": i + 1, "class": o["class"], "confidence": round(rr.uniform(0.12, 0.9) if o["class"] in ("backlight_strip", "led_strip") else rr.uniform(0.45, 0.95), 2), "review": False, "polygon": o["polygon"], "pose": None} for i, o in enumerate(ph["objects"])]
                lamp_cls = sorted({o["class"] for o in objs if o["class"] in ("backlight_strip", "led_strip")}) if haz else []
                hz = {"present": haz, "classes": lamp_cls, "count": len(lamp_cls), "message": "lamp" if haz else ""}
                if not haz:
                    objs = [o for o in objs if o["class"] not in ("backlight_strip", "led_strip")]
                img = ph["jpeg"]
            else:
                objs = [{"id": 1, "class": "backlight_strip", "confidence": round(random.uniform(0.12, 0.9), 2), "review": False, "polygon": (lambda x, y: [[x, y], [x + 300, y], [x + 300, y + 40], [x, y + 40]])(random.randint(40, 280), random.randint(40, 400)), "pose": None}] if haz else []
                hz = {"present": haz, "classes": ["backlight_strip"] if haz else [], "count": int(haz), "message": "lamp" if haz else ""}
                img = png
            store.record_request({"request_id": rid, "timestamp": iso(now - timedelta(minutes=last_min[st] + k * 17)), "station_id": st, "mode": "upload_2d", "model": model, "timing_ms": {"inference": 1.0, "total": 2.0},
                                  "hazard": hz, "warnings": [], "objects": objs}, img)
    for (rid, st), typ, note in zip(random.sample([i for i in ids if i[1] in ("posto-01", "posto-03")], 6), ("wrong_class", "lamp_not_detected", "wrong_pose", "other", "wrong_class", "other"),
                                    ("cable marked as connector", "lamp visible at the left edge", "", "bezel split in two", "", "")):
        store.record_report(rid, st, typ, note)
    for k, (rid, st) in enumerate(haz_ids):   # most lamp alerts were answered by the operator
        if k < 7:
            store.record_decision(rid, st, ["confirmed", "false_alarm", "confirmed_not_accessible", "false_alarm", "confirmed", "false_alarm", "confirmed"][k], "demo" if k % 3 == 0 else None)
    with sqlite3.connect(data_dir / "trace.db") as c:
        c.execute("UPDATE reports SET status = 'closed' WHERE id IN (1, 2)")   # reviewed by the engineer (the review page will do this)
    (data_dir / "training_queue.yaml").write_text(
        "queue:\n"
        f"  - {{model: yolo26x-seg, week: 48, when: '{(now + timedelta(hours=20)).astimezone().strftime('%Y-%m-%d %H:%M')}', note: demo}}\n"
        f"  - {{model: yolo26s-seg, week: 48, when: '{(now + timedelta(days=2)).astimezone().strftime('%Y-%m-%d %H:%M')}'}}\n"
        f"  - {{model: yolo26s-seg, week: 47, when: '{(now - timedelta(hours=3)).astimezone().strftime('%Y-%m-%d %H:%M')}'}}\n"
        "  - {model: yolo26x-seg, week: 49}\n", encoding="utf-8")


def write_fake_log(data_dir, rid, size, params, m50):
    """An invented training log for a demo run (the Log window of the Models page). Looks like the end of an Ultralytics log; nothing was really trained."""
    epochs, batch, n = int(params.get("epochs", 150)), params.get("batch", 2), 15
    out = [f"Ultralytics 8.4.208 (demo log) Python-3.14 torch-2.15 CUDA:0 (demo GPU)", f"engine/trainer: model=yolo26{size}-seg.pt, epochs={epochs}, batch={batch}, imgsz={params.get('imgsz', 640)}, seed={params.get('seed', 0)}",
           "Using 253 train, 54 val images for fraction=1.0", "Starting training for %d epochs..." % epochs, ""]
    for e in range(1, n + 1):
        k = 1 - 2.718 ** (-e / 4)
        out.append("      Epoch    GPU_mem   box_loss   seg_loss   cls_loss    l1_loss   sem_loss  Instances       Size")
        out.append(f"{e:>7}/{epochs:<5}{1.7:>6.2f}G{1.2 - .6 * k:>11.4g}{3.4 - 1.5 * k:>11.4g}{7.2 - 4.5 * k:>11.4g}{.02:>11.4g}{9.5:>11.4g}{12:>11}        640: 100% ━━━━━━━━━━━━ 127/127 2.4it/s")
        out.append("                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)     Mask(P          R      mAP50  mAP50-95)")
        out.append(f"                   all         54        170      0.6        0.5      {m50 * k + .02:.3f}      {m50 * k * .6:.3f}        0.6        0.5      {m50 * k:.3f}      {m50 * k * .6:.3f}")
    out += ["", f"EarlyStopping: training stopped early as no improvement observed in last 30 epochs (demo).", f"{epochs} epochs completed in 0.412 hours (demo).", f"Results saved to runs/demo/run{rid}"]
    d = data_dir / "run_logs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rid}.txt").write_text("\n".join(out) + "\n")


def seed_adminlog(data_dir):
    """Invented admin events for the Admin log page (spread over the last days; nobody did these)."""
    from fada_server.admin import AdminLog
    AdminLog(data_dir)   # makes the table
    now = datetime.now(timezone.utc)
    ev = [(5, "demo1", "login_ok_2fa"), (12, "demo1", "training_started:job 3"), (30, "demo2", "login_failed:wrong_password"), (31, "demo2", "login_ok_2fa"), (45, "demo2", "cvat_export:batch 4:6:task 12"),
          (70, "demo3", "training_export:6"), (95, "demo1", "training_approved:run 2:w47-r2"), (130, "demo1", "model_install:posto-02:w47-r2"), (240, "demo3", "cvat_token_saved"),
          (400, "demo1", "model_weights_deleted:demo-1"), (900, "demo2", "login_blocked"), (1500, "demo1", "password_changed"), (2600, "demo3", "station_revoked:posto-09"), (4000, "demo1", "training_scheduled:job 2:2026-11-20T21:00")]
    con = sqlite3.connect(data_dir / "admin.db")
    with con:
        for minutes, user, event in ev:
            con.execute("INSERT INTO admin_events(ts, username, ip, event) VALUES(?,?,?,?)", ((now - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ"), user, "192.168.1.%d" % (20 + len(user)), event))
    con.close()


def seed_training(data_dir, classes):
    """Fake training runs for the Training and Models pages (fake weights; numbers invented, not the real results)."""
    import yaml
    from fada_server import training_page as tp
    from fada_common.modelsync import MODEL_FILE, sha256_file
    st = tp.TrainingStore(data_dir / "training.db")
    random.seed(11)
    base = dict(tp.RECIPE, model="yolo26s-seg.pt")
    runs = [("s", "control", dict(base), 0.635, 0.62, "D2v4", True), ("x", "control", dict(base, model="yolo26x-seg.pt", batch=8), 0.696, 0.62, "D2v4", True),
            ("s", "everything", dict(base, mixup=0.2, copy_paste=0.5), 0.652, 0.58, "D2v4", False), ("s", "more flare", dict(base, degrees=60), 0.641, 0.64, "D2v4", False)]
    for i, (size, tag, params, m50, lamp, val, appr) in enumerate(runs, 1):
        folder = f"training_runs/demo{i}"
        (data_dir / folder).mkdir(parents=True, exist_ok=True)
        (data_dir / folder / "best.pt").write_bytes(b"PK" + bytes(2000))
        per = [{"cls": c, "n": random.randint(3, 60), "ap50": round(random.uniform(0.1, 0.9), 2)} for c in classes]
        rid = st.add_run("demo", size, tag, val, params, {"map50": m50, "lamp_recall": lamp, "lamp_fp": 0.2}, per, "", folder + "/best.pt", sha256_file(data_dir / folder / "best.pt"), 2002)
        write_fake_log(data_dir, rid, size, params, m50)
        if appr:
            ver = f"w47-r{rid}"
            dst = data_dir / "model_store" / ver
            dst.mkdir(parents=True, exist_ok=True)
            (dst / MODEL_FILE).write_bytes(b"PK" + bytes(2000))
            (dst / "model.yaml").write_text(yaml.safe_dump({"name": tp.SIZES[size], "version": ver, "size": size, "map50": m50, "sha256": sha256_file(dst / MODEL_FILE), "bytes": 2002}))
            st.approve(rid, "demo", ver)


def link_samples_to_requests(data_dir):
    """Demo only: fake samples get the request ids of the demo's alerts and reports"""
    import csv
    f = data_dir / "dataset_log" / "metadata.csv"
    if not f.exists():
        return
    with sqlite3.connect(data_dir / "trace.db") as c:
        ids = [r[0] for r in c.execute("SELECT request_id FROM requests q WHERE q.request_id LIKE 'demo-%' AND (q.hazard_present = 1 OR EXISTS (SELECT 1 FROM reports r WHERE r.request_id = q.request_id)) ORDER BY q.request_id")]
    with open(f, newline="") as fh:
        rd = csv.DictReader(fh); cols, rows = rd.fieldnames, list(rd)
    k = 0
    for r in rows:
        if (r.get("request_id") or "").startswith("demo-req-") and k < len(ids):
            r["request_id"] = ids[k]; k += 1
    if k:
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)


def seed_samples(data_dir, classes, version):
    """'Add to dataset' samples for the Samples to review page: REAL photos of D2 with their real polygons"""
    import io, json
    from PIL import Image, ImageDraw
    from fada_common.dataset import DatasetStore
    ds = DatasetStore(data_dir / "dataset_log", classes, version)
    random.seed(7)
    gen, _ = real_photos()
    for i in range(14):
        if gen:
            ph = gen[i % len(gen)]
            data, labs = ph["jpeg"], [{"class": o["class"], "polygon": o["polygon"]} for o in ph["objects"]]
        else:
            w, h = random.choice([(1280, 720), (1600, 1200), (800, 600)])
            im = Image.new("RGB", (w, h), (170, 175, 180)); dr = ImageDraw.Draw(im); labs = []
            for _ in range(random.randint(2, 5)):
                cls = random.choice(["main_board", "power_board", "cable", "backlight_strip", "led_strip", "lcd_glass", "front_bezel", "driver_board"])
                x, y = random.randint(20, w - 300), random.randint(20, h - 200); pw, ph_ = random.randint(120, 280), random.randint(30, 160)
                poly = [[x, y], [x + pw, y + random.randint(-10, 10)], [x + pw, y + ph_], [x, y + ph_]]
                dr.polygon([tuple(p) for p in poly], fill=(100 + random.randint(0, 80),) * 3); labs.append({"class": cls, "polygon": poly})
            b = io.BytesIO(); im.save(b, "JPEG"); data = b.getvalue()
        ds.add(random.choice(["posto-01", "posto-02", "posto-03"]), data, json.dumps(labs), f"demo-req-{i}", None, "yolo26s-seg", "demo-1", random.choice(["", "confirmed", "false_alarm"]), "no_hands", display_id=random.choice(["D10", "D11", "D12"]))


if "--empty" not in sys.argv:
    seed_demo(d)
    seed_training(d, s.classes)
    seed_adminlog(d)
    if not (keep_samples / "dataset_log" / "metadata.csv").exists():   # only the first time: later starts keep the samples (and their CVAT state)
        seed_samples(d, s.classes, s.classes_version)
    link_samples_to_requests(d)
def live_activity(data_dir):
    """Keeps the demo alive so the pages change on their own (simulated stations)"""
    import threading, time
    from fada_common.modelsync import ModelSync
    from fada_common.trace import TraceStore
    store, sync = TraceStore(data_dir, 14), ModelSync(data_dir, data_dir / "stations.yaml")
    gen_, lamps_ = real_photos()
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
    def loop():
        n, nxt = 0, {"posto-01": 0, "posto-02": 0}
        while True:
            now = time.time()
            sync.heartbeat("posto-02", True, {"name": "yolo26s-seg", "version": "v3-D1w", "sha256": None}, 50000.0)
            for st in nxt:
                if now >= nxt[st]:
                    nxt[st] = now + random.uniform(15, 40); n += 1; rid = f"live-{st[-2:]}-{n:05d}"
                    haz = random.random() < 0.15
                    ph = (random.choice(lamps_) if haz else random.choice(gen_)) if gen_ and lamps_ else None   # a real photo with its real polygons, when the dataset is here
                    objs = [{"id": i + 1, "class": o["class"], "confidence": round(random.uniform(0.2, 0.9), 2), "review": False, "polygon": o["polygon"], "pose": None} for i, o in enumerate(ph["objects"])
                            if haz or o["class"] not in ("backlight_strip", "led_strip")] if ph else []
                    lamp_cls = sorted({o["class"] for o in objs if o["class"] in ("backlight_strip", "led_strip")}) if haz and ph else (["backlight_strip"] if haz else [])
                    store.record_request({"request_id": rid, "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "station_id": st, "mode": "upload_2d",
                                          "model": {"name": "yolo26s-seg", "version": "v3-D1w", "size": "s"}, "timing_ms": {"inference": 1.0, "total": 2.0},
                                          "hazard": {"present": haz, "classes": lamp_cls, "count": len(lamp_cls), "message": "lamp" if haz else ""}, "warnings": [], "objects": objs}, ph["jpeg"] if ph else png)
                    if haz:
                        store.record_decision(rid, st, random.choice(["confirmed", "confirmed_not_accessible", "false_alarm"]))
                    if random.random() < 0.15:
                        store.record_report(rid, st, random.choice(["wrong_class", "other", "wrong_pose"]), "live demo")
                    if random.random() < 0.25:
                        store.record_display(st)
            time.sleep(10)
    threading.Thread(target=loop, daemon=True).start()


if "--empty" not in sys.argv and "--static" not in sys.argv:
    live_activity(d)
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8001
print(f"http://127.0.0.1:{PORT}/admin/login" + ("" if FIRST else f"\nuser root (root) / demo / demo2fa, password {password}\n2FA secret of demo2fa: {secret}"), flush=True)
uvicorn.run(create_app(s, FakeDetector()), host="127.0.0.1", port=PORT, log_level="warning")
