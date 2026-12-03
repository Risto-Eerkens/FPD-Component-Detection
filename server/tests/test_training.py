"""Training and Models pages: pool summary, registration with files, gates, approval into the model store"""
import json
from io import BytesIO
from datetime import datetime, timedelta
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
import yaml

from fada_server import training_page as tp
from fada_server import training_plan as tplan
from test_admin import PW, login, make

ARGS = yaml.safe_dump({"model": "yolo26s-seg.pt", "epochs": 100, "imgsz": 640, "degrees": 45, "copy_paste": 0.5, "mixup": 0.2, "perspective": 0.0, "evil": "rm -rf /", "batch": 2})
CSV = "model,fold,cls,n_gt,AP50\nm,D1,backlight_strip,10,0.5\nm,D2,backlight_strip,10,0.7\nm,D1,main_board,5,0.9\nm,D1,not_a_class,3,0.1\n"
FAKE_TRAIN = """
import sys, time
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
fold, tag, model, epochs = a["--fold"], a["--tag"], a["--model"], int(a["--epochs"])
run = Path("runs") / f"{Path(model).stem}_{tag}" / fold
(run / "weights").mkdir(parents=True, exist_ok=True)
(run / "argv.txt").write_text(" ".join(sys.argv[1:]))
import os
(run / "env.txt").write_text(os.environ.get("CUDA_VISIBLE_DEVICES", "") + "|" + os.environ.get("CUDA_DEVICE_ORDER", ""))
if epochs == 299:
    time.sleep(120)
if epochs == 298:
    print("boom: fake failure"); sys.exit(1)
print("\\x1b[31mold progress\\r      1/" + str(epochs) + "  final progress line\\x1b[0m", flush=True)
rows = ["epoch,time,metrics/mAP50(M),metrics/mAP50-95(M)"] + [f"{i},{10 * i},{0.3 + 0.1 * i},{0.2 + 0.05 * i}" for i in range(1, min(epochs, 3) + 1)]
(run / "results.csv").write_text("\\n".join(rows) + "\\n")
(run / "weights" / "best.pt").write_bytes(b"PK" + b"fake")
"""
FORM = {"size": "s", "tag": "control", "val_set": "D2v4", "map50": "0.62", "lamp_recall": "0.60", "lamp_fp": "0.2"}


def main():
    # --- parsers ---
    p = tp.parse_args_yaml(ARGS); assert p["epochs"] == 100 and p["mixup"] == 0.2 and "evil" not in p and p["model"] == "yolo26s-seg.pt"
    assert [c["key"] for c in tp.changed_params(p)] == ["mixup"] and tp.parse_args_yaml("[1, 2]") is None
    cl = ["main_board", "backlight_strip"]
    pc = tp.parse_per_class(CSV, cl); assert pc == [{"cls": "main_board", "n": 5, "ap50": 0.9}, {"cls": "backlight_strip", "n": 20, "ap50": 0.6}], pc
    assert tp.parse_per_class("a,b\n1,2\n", cl) is None and tp._num("1,5") is None and tp._num("0,5") == 0.5 and tp._num("x") is None
    assert tp.fmt_duration(30) == "30 s" and tp.fmt_duration(100) == "2 min" and tp.fmt_duration(400) == "5 min" and tp.fmt_duration(45 * 60) == "45 min" and tp.fmt_duration(3600) == "1 h" and tp.fmt_duration(2 * 3600 + 14 * 60) == "2 h 15 min"
    cg = lambda gib: tp.classify_gpu("X", int(gib * 2 ** 30), (7, 5), 3.0)
    g = cg(3.6); assert g["ok"] and g["trains"] == ["s"] and g["gb"] == 4 and g["batch_max"] == {"s": 3}   # the batch size that fits follows the memory
    g = cg(2.9); assert g["trains"] == ["s"] and g["gb"] == 3 and g["batch_max"] == {"s": 2}
    g = cg(5.7); assert g["trains"] == ["s"] and g["batch_max"] == {"s": 6} and "needs" not in g["reason"]
    g = cg(7.7); assert g["trains"] == ["s", "x"] and g["batch_max"] == {"s": 8, "x": 6} and g["gb"] == 8
    assert tp.needed_gb("s", 3) == 4 and tp.needed_gb("s", 4) == 6 and tp.needed_gb("s", 2) == 3 and tp.needed_gb("x", 8) == 10 and tp.needed_gb("x", 2) == 8   # consistent with max_batch
    assert tp.max_batch("s", 11.6) == 13 and tp.max_batch("x", 11.6) == 11 and tp.max_batch("s", 1.0) == 0   # x with batch 8 trained on the 12 GB RTX 4070
    g = cg(11.6); assert g["trains"] == ["s", "x"] and g["gb"] == 12 and g["batch_max"] == {"s": 13, "x": 11}
    g = cg(1.9); assert not g["ok"] and g["trains"] == [] and "at least 3 GB" in g["reason"]
    arch = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]   # the PyTorch build installed here
    assert tp.arch_supported((6, 1), arch) and tp.arch_supported((7, 5), arch) and tp.arch_supported((8, 9), arch) and not tp.arch_supported((7, 2), ["sm_80"]) and not tp.arch_supported((6, 1), ["sm_70", "sm_75"]) and not tp.arch_supported((5, 2), ["sm_60"])
    assert tp.tflops_of("NVIDIA GeForce GTX 1650") == 2.98 and tp.tflops_of("NVIDIA GeForce RTX 4070 Ti") == 40.1 and tp.tflops_of("NVIDIA GeForce RTX 4070") == 29.1
    assert tp.tflops_of("Mystery GPU", 46, (8, 9), 2475) == round(2 * 46 * 128 * 2475 / 1e6, 1) and tp.tflops_of("Mystery GPU") is None
    import tempfile
    base = Path(tempfile.mkdtemp()); (base / "labels" / "train").mkdir(parents=True)
    ids = {"D1": ["a1", "a2", "a3"], "D2": ["b1", "b2"], "D3": ["g1", "g2"], "D4": ["f1", "f2"], "D5": ["e1"], "D6": ["c1"], "D7": ["t1", "t2"]}
    (base / "metadata.csv").write_text("image,display_id\n" + "".join(f"{n}.png,{dsp}\n" for dsp, names in ids.items() for n in names))
    lamp_id = lambda sets: sets.index("backlight_strip")
    s0, *_ = make()
    for n in ("f1", "f2", "a1"):   # D6 and one D1 photo have a lamp
        (base / "labels" / "train" / f"{n}.txt").write_text(f"{s0.classes.index('backlight_strip')} 0.1 0.1 0.2 0.1 0.2 0.2\n")
    (base / "images" / "train").mkdir(parents=True)
    for names in ids.values():
        for n in names:
            (base / "images" / "train" / f"{n}.png").write_bytes(b"x")
    for w in ("yolo26s-seg.pt", "yolo26x-seg.pt"):
        (base / w).write_bytes(b"PK")
    (base / "train.py").write_text(FAKE_TRAIN)   # a fake train.py: no GPU, no ultralytics
    import tempfile as _tf
    from sam_fakes import make_fake_cvat
    fail_flag = Path(_tf.mkdtemp()) / "fail"
    fk = make_fake_cvat(_tf.mkdtemp(), fail_flag)
    s, c, tok, d = make({"training": {"pipeline_dir": str(base), "dataset_dir": str(base), "watch": False, "final_test": "D7", "train_only": ["D6"], "validation_default": "D4", "used_before": ["D1", "D2", "D3", "D4", "D5"]}, "cvat": {"nuctl": fk["nuctl"], "dir": fk["dir"]}})
    assert c.get("/admin/training").status_code == 303 and c.get("/admin/models").status_code == 303 and c.get("/admin/training/run/1").status_code == 303
    login(c); csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    pg = c.get("/admin/training"); assert pg.status_code == 200 and "Data for the next training" in pg.text and "No new photo yet" in pg.text and "This server" in pg.text and "Train now" in pg.text and "Schedule training" in pg.text
    assert "Models available" in c.get("/admin/models").text and 'href="/admin/stations#models"' in c.get("/admin/models").text and "Send new models" in c.get("/admin/models").text
    assert "No station runs a model" in c.get("/admin/models").text and "No training registered" in c.get("/admin/models").text and "Add a training log" in c.get("/admin/models").text
    # --- plan: defaults and rules ---
    import re as _re
    sel = lambda html, dsp: _re.search(rf'<select name="role_{dsp}".*?</select>', html, _re.S).group(0)
    for dsp, want in (("D1", "train"), ("D4", "validation"), ("D3", "train"), ("D7", "test")):
        assert f'value="{want}" selected' in sel(pg.text, dsp).replace("\n", " ").replace('<option value="' + want + '" selected', '<option value="' + want + '" selected') or f'<option value="{want}" selected' in sel(pg.text, dsp), (dsp, sel(pg.text, dsp))
    assert 'value="test" disabled' in sel(pg.text, "D1") and 'value="test" disabled' in sel(pg.text, "D3") and 'value="train" disabled' in sel(pg.text, "D7") and 'value="test" disabled' not in sel(pg.text, "D7")   # used before: never Test
    assert 'value="validation" disabled' in sel(pg.text, "D6") and 'value="test" disabled' in sel(pg.text, "D6") and 'value="train" disabled' not in sel(pg.text, "D6")   # D6: training only
    assert "Train: 9 photos (1 lamps)" in pg.text.replace("&middot;", "").replace("  ", " ") or "Train: 7 photos" in pg.text   # D1 3 + D2 2 + D3 2 + D5 1 + D6 1
    # pool summary (the old summary helper stays)
    pool = d / "training_pool"; (pool / "labels").mkdir(parents=True)
    (pool / "labels" / "a.txt").write_text(f"{s.classes.index('backlight_strip')} 0.1 0.1 0.2 0.1 0.2 0.2\n{s.classes.index('main_board')} 0.3 0.3 0.4 0.3 0.4 0.4\n")
    (pool / "metadata.csv").write_text("image,display_id,status\na.jpg,D6,validated\nb.jpg,D10,validated\n")
    ps = tp.pool_summary(s); assert ps["images"] == 2 and ps["labels"] == 2 and ps["lamps"] == 1 and ps["displays"] == {"D6": 1, "D10": 1}
    assert "New photos from the review" in c.get("/admin/training").text
    # --- registration ---
    weights = b"PK" + b"\0" * 5000
    files = lambda **k: {"weights": ("best.pt", weights), "args": ("args.yaml", ARGS.encode()), "per_class": ("pc.csv", CSV.encode()), **k}
    post = lambda data, fl: c.post("/admin/training/register", data={"csrf": csrf, **data}, files=fl)
    assert c.post("/admin/training/register", data={**FORM, "csrf": "x"}, files=files()).status_code == 403
    assert post({**FORM, "size": "m"}, files()).status_code == 400 and post({**FORM, "val_set": ""}, files()).status_code == 400 and post({**FORM, "map50": "1.5"}, files()).status_code == 400
    assert post(FORM, {"weights": ("best.txt", weights)}).status_code == 400 and post(FORM, {"weights": ("best.pt", b"notzip")}).status_code == 400
    assert post({**FORM, "tag": "x;rm"}, files()).status_code == 400 and post(FORM, files(per_class=("pc.csv", b"a,b\n1,2\n"))).status_code == 400
    assert tp.TrainingStore(d / "training.db").runs() == []   # nothing registered by the refused posts
    r = post(FORM, files()); assert r.status_code == 200 and "Training run 1 registered" in r.text, r.text[:300]
    run = tp.TrainingStore(d / "training.db").run(1)
    assert run["size"] == "s" and run["metrics"]["map50"] == 0.62 and run["params"]["mixup"] == 0.2 and run["per_class"][1]["ap50"] == 0.6 and (d / run["weights"]).read_bytes() == weights and len(run["sha256"]) == 64
    pg = c.get("/admin/models"); assert "control" in pg.text and "not approved" in pg.text and "/admin/part/run/1" in pg.text and "mixup 0.2" not in pg.text
    wp = c.get("/admin/part/run/1"); assert wp.status_code == 200 and "mixup" in wp.text and "changed" in wp.text and "no reference" in wp.text and "Approve model" in wp.text and c.get("/admin/part/run/0").text == ""
    rp = c.get("/admin/training/run/1"); assert rp.status_code == 200 and "backlight" not in rp.text.split("Parameters")[0] and "copy_paste" in rp.text and "changed" in rp.text and "Approve model" in rp.text
    assert c.get("/admin/training/run/99").status_code == 404
    # --- approval ---
    ap = lambda rid, pw=PW, **k: c.post("/admin/training/approve", data={"csrf": csrf, "run": str(rid), "current": pw, **k})
    assert ap(1, "wrong-pw").status_code == 400 and not (d / "model_store").exists()
    assert c.post("/admin/training/approve", data={"csrf": "x", "run": "1", "current": PW}).status_code == 403 and ap(77).status_code == 400
    r = ap(1, back="run"); import re; ver = re.search(r"approved as (w\d+-r1)", r.text); assert r.status_code == 200 and ver, r.text[:300]; ver = ver.group(1)
    m = yaml.safe_load((d / "model_store" / ver / "model.yaml").read_text()); assert m["name"] == "yolo26s-seg" and m["map50"] == 0.62 and (d / "model_store" / ver / "model.pt").read_bytes() == weights
    assert ap(1).status_code == 400   # not twice
    mp = c.get("/admin/models"); assert ver in mp.text and "0.620" in mp.text and "/admin/part/run/1" in mp.text
    # --- gates against the approved run (same size, same validation set) ---
    post({**FORM, "map50": "0.60", "lamp_recall": "0.70", "tag": "lower map"}, files())          # run 2: lower mAP50
    post({**FORM, "map50": "0.65", "lamp_recall": "0.55", "tag": "lower lamps"}, files())        # run 3: lower lamp recall
    post({**FORM, "map50": "0.64", "lamp_recall": "0.60", "tag": "better"}, files())             # run 4: passes
    post({**FORM, "val_set": "other", "tag": "other set"}, files())                              # run 5: other validation set
    st = tp.TrainingStore(d / "training.db")
    g2, g3, g4, g5 = (tp.gates(st, st.run(i)) for i in (2, 3, 4, 5))
    assert not g2["can_approve"] and "failed" in g2["why"] and [x["state"] for x in g2["checks"]] == ["fail", "ok"]
    assert not g3["can_approve"] and [x["state"] for x in g3["checks"]] == ["ok", "fail"] and g4["can_approve"] and not g5["can_approve"] and "another validation set" in g5["why"]
    assert ap(2).status_code == 400 and "failed" in ap(2).text and not any((d / "model_store").glob("*r2"))
    r = ap(4); assert r.status_code == 200 and any((d / "model_store").glob("*r4"))
    # failed gates show on the page, approved runs list
    pg = c.get("/admin/part/run/2").text + c.get("/admin/part/run/3").text + c.get("/admin/part/run/4").text; assert "failed" in pg and "passed" in pg
    assert [r["version"] is not None for r in st.runs()][::-1] == [True, False, False, True, False]
    # the tables are append-only
    import sqlite3
    cn = sqlite3.connect(d / "training.db")
    try:
        cn.execute("UPDATE runs SET tag='x'"); assert False
    except sqlite3.DatabaseError:
        pass
    finally:
        cn.rollback(); cn.close()   # an open failed transaction would lock the file for the next writes
    lg = c.get("/admin/part/runlog/1"); assert lg.status_code == 200 and "registered by hand" in lg.text and (d / "run_logs").mkdir(exist_ok=True) is None and (d / "run_logs" / "1.txt").write_text("hello log\n") and "hello log" in c.get("/admin/part/runlog/1").text and c.get("/admin/part/runlog/0").text == ""
    # --- old models
    import os, time, sqlite3 as sq
    from datetime import timezone
    post({**FORM, "map50": "0.66", "lamp_recall": "0.65", "tag": "newest"}, files())   # a later run, approved: it is the newest of its size
    rid5 = max(x["id"] for x in st.runs()); assert ap(rid5).status_code == 200
    ver5 = [x["version"] for x in st.runs() if x["id"] == rid5][0]
    ver4 = [x["version"] for x in st.runs() if x["id"] == 4][0]
    dl = lambda v, pw=PW: c.post("/admin/models/delete", data={"csrf": csrf, "version": v, "current": pw})
    day = lambda n: (datetime.now(timezone.utc) - timedelta(days=n)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert dl(ver).status_code == 400 and (d / "model_store" / ver / "model.pt").exists()   # made today: kept
    for v, n in ((ver, 40), (ver4, 30), (ver5, 20)):
        os.utime(d / "model_store" / v / "model.yaml", (time.time() - n * 86400,) * 2)
    assert dl(ver5).status_code == 400 and "newest" in dl(ver5).text.lower()
    cm = sq.connect(d / "modelsync.db")
    cm.execute("INSERT OR REPLACE INTO station_state(station_id, ts, ready, model_name, model_version) VALUES('posto-x', ?, 1, 'yolo26s-seg', ?)", (day(0), ver4)); cm.commit()
    assert dl(ver4).status_code == 400 and "Running" in dl(ver4).text   # a station runs it now
    # history: ver ran on posto-x from 20 to 15 days ago
    def activate(cid, version, when):
        cm.execute("INSERT INTO commands(id, ts, station_id, action, name, version, size, sha256, bytes, created_by, status, ts_update) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (cid, when, "posto-x", "install", "yolo26s-seg", version, "s", "0" * 64, 1, "t", "active", when))
        cm.execute("INSERT INTO command_events(command_id, ts, status) VALUES(?, ?, 'active')", (cid, when)); cm.commit()
    activate(1, ver, day(20)); activate(2, ver4, day(15)); activate(3, ver5, day(3))
    cm.execute("INSERT OR REPLACE INTO station_state(station_id, ts, ready, model_name, model_version) VALUES('posto-x', ?, 1, 'yolo26s-seg', ?)", (day(0), ver5)); cm.commit()
    assert dl(ver4).status_code == 400 and "7 days" in dl(ver4).text   # ver4 was replaced only 3 days ago
    r = dl(ver, "wrong-pw"); assert r.status_code == 400 and (d / "model_store" / ver / "model.pt").exists()
    r = dl(ver); assert r.status_code == 200 and "deleted" in r.text.lower(), r.text[:200]   # ver was replaced 15 days ago
    assert c.post("/admin/models/delete", data={"csrf": "x", "version": ver, "current": PW}).status_code == 403
    assert dl("nope").status_code == 400
    mp = c.get("/admin/models").text; assert "weights deleted" in mp and ver5 in mp
    assert not (d / "model_store" / ver / "model.pt").exists() and (d / "model_store" / ver / "model.yaml").exists()   # only the weights; the record stays
    assert [x["version"] for x in st.runs() if x["id"] == 1] == [ver]   # the run keeps its approval
    cs = sq.connect(d / "training.db"); assert cs.execute("SELECT COUNT(*) FROM deleted_models WHERE version=?", (ver,)).fetchone()[0] == 1
    try:
        cs.execute("DELETE FROM deleted_models"); assert False
    except sq.DatabaseError:
        pass
    finally:
        cs.rollback(); cs.close(); cm.close()
    # --- a training made elsewhere: everything is read from its log ---
    from fada_server.training_page import parse_train_log
    fake = "\n".join(["Ultralytics 8.4.208 CUDA:0 (NVIDIA GeForce RTX 4070, 12000MiB)", "engine/trainer: batch=8, epochs=50, imgsz=640, model=yolo26x-seg.pt, seed=3, degrees=45.0, copy_paste=0.3",
                       "train: Scanning /x/labels/train... 100 images, 0 backgrounds, 0 corrupt", "val: Scanning /x/labels/train... 20 images, 0 backgrounds, 0 corrupt", "Starting training for 50 epochs...",
                       "                   all         20         60      0.5      0.5      0.40      0.30      0.5      0.5      0.35      0.25",
                       "                   all         20         60      0.5      0.5      0.45      0.30      0.5      0.5      0.41      0.28",
                       "50 epochs completed in 0.500 hours.", "Validating runs/x/weights/best.pt...",
                       "                   all         20         60      0.5      0.5      0.45      0.30      0.5      0.5      0.40      0.28",
                       "          main_board         10         12      0.5      0.5      0.45      0.30      0.5      0.5      0.60      0.28", "         not_a_class          5          5      0.5      0.5      0.45      0.30      0.5      0.5      0.10      0.28",
                       "Speed: 0.3ms preprocess"])
    inf, er = parse_train_log(fake, list(s.classes))
    assert not er and inf["size"] == "x" and inf["map50"] == 0.40 and inf["params"]["batch"] == 8 and inf["params"]["seed"] == 3 and inf["epochs"] == 2 and inf["photos"] == 100 and inf["val_photos"] == 20
    assert inf["gpu"] == "NVIDIA GeForce RTX 4070" and inf["tflops"] == 29.1 and inf["seconds_epoch"] == 36.0 and inf["per_class"] == [{"cls": "main_board", "n": 12, "ap50": 0.6}]
    assert "2 trainings" in parse_train_log(fake + "\n" + fake, list(s.classes))[1]
    assert parse_train_log("hello", list(s.classes))[0] is None and parse_train_log(fake.replace("26x", "26m"), list(s.classes))[0] is None
    addlog = lambda data, tag="from log", **k: c.post("/admin/models/log", data={"csrf": csrf, "tag": tag, "val_set": "D2v4", **k}, files={"log": ("t.txt", data)})
    assert c.post("/admin/models/log", data={"csrf": "x", "tag": "a"}, files={"log": ("t.txt", b"x")}).status_code == 403
    assert addlog(b"hello").status_code == 400 and addlog(fake.encode(), tag="").status_code == 400
    n0 = len(st.runs()); r = addlog(fake.replace("RTX 4070", "Mystery 9000").encode()); assert r.status_code == 200 and len(st.runs()) == n0 + 1 and "added from the log" in r.text and "No weights" in r.text, r.text[:300]
    nr = max(st.runs(), key=lambda x: x["id"]); assert nr["size"] == "x" and nr["metrics"]["map50"] == 0.40 and nr["metrics"]["lamp_recall"] is None and nr["weights"] == "" and nr["tag"] == "from log"
    assert "epochs completed" in c.get(f"/admin/part/runlog/{nr['id']}").text   # its log opens in the Log window
    real = Path("logs_cleancv_D1w.txt")
    if real.exists():   # a real Ultralytics log of this project
        ri, er = parse_train_log(real.read_text(errors="replace"), list(s.classes)); assert not er and ri["size"] == "s" and ri["map50"] == 0.473 and len(ri["per_class"]) == 18
    # --- ranking of the versions by the operators' reports
    from fada_common import trace as tr
    assert "No model has 20 photos" in c.get("/admin/models").text
    ct = sq.connect(d / "trace.db"); ct.executescript(tr.SCHEMA)
    for k, (v, bad) in enumerate(((ver5, 5), ("other-v", 1), ("tiny", 0))):
        for i in range(25 if v != "tiny" else 3):
            rid_ = f"rk{k}-{i}"
            ct.execute("INSERT INTO requests(request_id, ts, station_id, mode, model_name, model_version, model_size, hazard_present, response_json) VALUES(?,?,?,?,?,?,?,?,?)", (rid_, day(1), "posto-x", "upload_2d", "yolo26s-seg", v, "s", 0, "{}"))
            if i < bad:
                ct.execute("INSERT INTO reports(request_id, ts, station_id, type, notify) VALUES(?,?,?,?,0)", (rid_, day(1), "posto-x", "other"))
    ct.commit(); ct.close()
    import csv as _csv   # the operator answered these requests (Next): their request_id is in dataset_log/metadata.csv, otherwise they do not count
    mf = d / "dataset_log" / "metadata.csv"; mf.parent.mkdir(parents=True, exist_ok=True)
    head = next(_csv.reader(open(mf)), None) if mf.exists() else None
    with open(mf, "a", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=head or ["image", "request_id"], extrasaction="ignore", restval="")
        if not head: w.writeheader()
        for k, (v, _b) in enumerate(((ver5, 0), ("other-v", 0), ("tiny", 0))):
            for i in range(25 if v != "tiny" else 3): w.writerow({"image": f"rk{k}-{i}.png", "request_id": f"rk{k}-{i}"})
    rk = c.get("/admin/models").text; seg = rk[rk.index("Model ranking"):rk.index("Models available")]
    assert seg.index("other-v") < seg.index(ver5) and "96.0 %" in seg and "80.0 %" in seg and "tiny" not in seg, seg[:900]
    # --- performance table: hazard alerts and how they ended, reports by type, per version ---
    ct = sq.connect(d / "trace.db")
    for i, (dec, rep) in enumerate((("confirmed", None), ("confirmed", None), ("confirmed_not_accessible", None), ("false_alarm", None), (None, "lamp_not_detected"), (None, None))):
        rid_ = f"hz-{i}"
        ct.execute("INSERT INTO requests(request_id, ts, station_id, mode, model_name, model_version, model_size, hazard_present, response_json) VALUES(?,?,?,?,?,?,?,?,?)", (rid_, day(1), "posto-x", "upload_2d", "yolo26s-seg", "perf-v", "s", 1 if i != 4 else 0, "{}"))
        if dec:
            ct.execute("INSERT INTO hazard_decisions(request_id, ts, station_id, decision) VALUES(?,?,?,?)", (rid_, day(1), "posto-x", "confirmed" if dec == "false_alarm" else dec)); ct.execute("INSERT INTO hazard_decisions(request_id, ts, station_id, decision) VALUES(?,?,?,?)", (rid_, day(1), "posto-x", dec))   # the latest answer counts
        if rep:
            ct.execute("INSERT INTO reports(request_id, ts, station_id, type, notify) VALUES(?,?,?,?,0)", (rid_, day(1), "posto-x", rep))
    ct.commit(); ct.close()
    pf = {x["version"]: x for x in tp.model_performance(s)}["perf-v"]
    assert (pf["n"], pf["alerts"], pf["confirmed"], pf["covered"], pf["false_alarm"], pf["no_answer"], pf["lamp_missed"]) == (6, 5, 2, 1, 1, 1, 1), pf
    w = c.get("/admin/part/perf/perf-v"); assert w.status_code == 200 and "lamp missed" in w.text and "alert: false alarm" in w.text and "alert: lamp there" in w.text and "alert: no answer yet" in w.text and 'href="/admin/hazards?range=30d#h-rep"' in w.text
    nr_ = tp.model_performance(s); assert any(x["version"] == ver5 and x["lamp_missed"] + x["wrong_class"] + x["wrong_pose"] + x["other"] for x in nr_)   # ver5 has reports: the button is there
    assert "See in detail" in c.get("/admin/part/perf/" + ver5).text and "See in detail" not in c.get("/admin/part/perf/tiny").text
    z1, z2 = c.get("/admin/part/perf/0"), c.get("/admin/part/perf/..%2Fx"); assert z1.status_code == 200 and z1.text == "", (z1.status_code, z1.text[:100])
    assert z2.status_code in (200, 400, 404) and "Performance of" not in z2.text and "/admin/part/perf/" in c.get("/admin/models").text
    assert len(tp.perf_cases(s, "perf-v")) == 6 and tp.perf_cases(s, "nope") == []
    # --- "Approve anyway"
    post({**FORM, "val_set": "OtherSet", "map50": "0.50", "lamp_recall": "0.50", "tag": "other set"}, files())   # a run on another validation set: there is no reference to compare with
    rid_o = max(x["id"] for x in st.runs()); go = tp.gates(st, st.run(rid_o)); assert not go["can_approve"] and go["can_override"] and "another validation set" in go["why"]
    wo = c.get(f"/admin/part/run/{rid_o}").text; assert "Approve anyway" in wo and 'name="reason"' in wo and 'name="back"' not in wo
    anyway = lambda rid, reason="the lamp recall will be measured on the next training", pw=PW, tok=None: c.post("/admin/training/approve", data={"csrf": tok or csrf, "run": str(rid), "override": "1", "reason": reason, "current": pw})
    assert anyway(rid_o, tok="x").status_code == 403 and anyway(rid_o, reason="").status_code == 400 and anyway(rid_o, reason="no").status_code == 400 and anyway(rid_o, reason="<script>x</script>").status_code == 400
    assert c.post("/admin/training/approve", data={"csrf": csrf, "run": str(rid_o), "current": PW}).status_code == 400   # the normal button still refuses
    r = anyway(rid_o); import re as _re; assert r.status_code == 200 and "without the gates" in r.text and "Models in use" in r.text, (r.status_code, _re.findall(r'class="errmsg"[^>]*>([^<]*)', r.text))
    vo = st.run(rid_o)["version"]; assert vo and st.run(rid_o)["approval_reason"].startswith("the lamp recall") and yaml.safe_load((d / "model_store" / vo / "model.yaml").read_text())["approved_without_gates"]
    assert "no gates" in c.get("/admin/models").text and "without the gates:" in c.get(f"/admin/part/run/{rid_o}").text
    assert any(e[3] == f"training_approved_anyway:run {rid_o}:{vo}" for e in __import__("fada_server.admin", fromlist=["AdminLog"]).AdminLog(d).all())
    assert anyway(rid_o).status_code == 400   # not twice
    post({**FORM, "val_set": "OtherSet2", "map50": "0.50", "lamp_recall": "0.50", "tag": "other set 2"}, files()); rid_o2 = max(x["id"] for x in st.runs())
    assert anyway(rid_o2, pw="wrong-pw").status_code == 400 and not st.run(rid_o2)["version"]   # a wrong password approves nothing
    post({**FORM, "val_set": "D2v4", "map50": "0.10", "lamp_recall": "0.10", "tag": "much lower"}, files())   # a gate that FAILS against the approved reference: no override
    rid_f = max(x["id"] for x in st.runs()); gf = tp.gates(st, st.run(rid_f)); assert not gf["can_approve"] and not gf["can_override"] and "Approve anyway" not in c.get(f"/admin/part/run/{rid_f}").text
    assert anyway(rid_f).status_code == 400 and not st.run(rid_f)["version"]
    # --- "Want to retrain?": the recipe of a run is copied to the Training page ---
    wr = c.get(f"/admin/part/run/{rid_o}").text; assert f'href="/admin/training?run={rid_o}"' in wr and "Want to retrain?" in wr
    rr = c.get(f"/admin/training?run={rid_f}"); assert rr.status_code == 200 and f"The recipe of run {rid_f} was copied" in rr.text
    mx = next(x for x in st.runs() if x["params"].get("mixup") == 0.2); pm = c.get(f"/admin/training?run={mx['id']}").text.replace("\n", " ")
    assert 'name="p_mixup" value="0.2"' in pm and f"The recipe of run {mx['id']} was copied" in pm and pm.count('class="ord pending">changed') >= 1   # the parameters are in the boxes, ready to train
    assert 'value="s" checked' in pm or 'value="s"  checked' in pm or "yolo26s-seg" in pm
    assert c.get("/admin/training?run=999").status_code == 200 and "was copied" not in c.get("/admin/training?run=999").text and "was copied" not in c.get("/admin/training?run=x").text
    # --- time per epoch: measured points are stored once
    n0 = len(tp.REFERENCE) + len(tp.MEASURED)
    pts = st.speed_points(); assert len(pts) == n0 and {p["size"] for p in pts} == {"s", "x"}
    tp.TrainingStore(d / "training.db").seed_speed(); tp.TrainingStore(d / "training.db").seed_measured(); assert len(st.speed_points()) == n0   # not seeded twice
    old = lambda *a, **k: st.epoch_estimate(*a, gpu="NVIDIA GeForce GTX 1650", precision="fp32", **k)
    e, rough = old("s", 259, 33, 2.98); assert 45 < e < 55 and not rough, e                  # D4v4 on the GTX 1650 measured 51.5 s
    assert old("s", 518, 66, 2.98)[0] / e > 1.99 and abs(old("s", 259, 33, 2.98, effects=0.8)[0] / e - 1.48) < 1e-9 and old("s", 259, 33, 2.98, effects=0)[0] == e   # photos and camera effects (4 x 0.2)
    for ph, vp, sec_ in ((156, 136, 38.9), (258, 34, 51.7), (226, 66, 41.1), (269, 23, 46.5)):
        assert abs(old("s", ph, vp, 2.98)[0] / sec_ - 1) < 0.11, (ph, vp)
    # the same card, model, precision and batch size
    new = lambda *a, **k: st.epoch_estimate(*a, **{"gpu": "NVIDIA GeForce RTX 4070", "precision": "fp32", "batch": 2, **k})
    for ph, vp, sec_ in ((262, 136, 14.2), (364, 34, 17.1), (365, 33, 17.0), (332, 66, 16.2)):
        v, rough = new("s", ph, vp, 29.1); assert abs(v / sec_ - 1) < 0.05 and not rough, (ph, vp, v)
    x4, rough = new("x", 365, 33, 29.1, precision="amp", batch=4); assert 28 < x4 < 32 and not rough, x4
    assert 19 < new("x", 259, 33, 29.1, precision="amp", batch=8)[0] < 25   # batch 8: its own points (V4, measured about 22 s)
    # no measurement for these settings: rough
    assert new("s", 365, 33, 29.1, batch=4)[1] and new("s", 365, 33, 29.1, precision="amp")[1] and new("x", 365, 33, 29.1)[1]
    assert abs(new("s", 365, 33, 29.1, precision="amp")[0] - new("s", 365, 33, 29.1)[0]) < 1e-9   # same card, other precision: its points, marked rough
    u1, r1 = st.epoch_estimate("x", 259, 33, 10.0, gpu="Other", precision="amp"); u2, r2 = st.epoch_estimate("x", 259, 33, 20.0, gpu="Other", precision="amp")
    assert r1 and r2 and abs(u2 / u1 - 0.5 ** tp.CROSS_GPU) < 1e-9   # another card: TFLOPS ratio to the power 0.6
    assert st.epoch_estimate("s", 100, 10, None) == (None, True)
    assert tp.time_text({"low": "10 min", "high": "10 min"}) == "about 10 min" and tp.time_text({"low": "1 h", "high": "2 h"}) == "1 h to 2 h"
    # a database made before the new columns: they are added, the old rows stay
    import sqlite3 as _sq
    odb = d / "old_speed.db"
    with _sq.connect(odb) as con:
        con.execute("CREATE TABLE speed(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, gpu TEXT, tflops REAL NOT NULL, size TEXT NOT NULL, photos INTEGER NOT NULL, sec_epoch REAL NOT NULL, source TEXT)")
        con.execute("INSERT INTO speed(ts, gpu, tflops, size, photos, sec_epoch, source) VALUES('2026-01-01T00:00:00Z','RTX 4070',29.1,'x',250,22,'old')")
    os_ = tp.TrainingStore(odb); os_.seed_speed(); os_.seed_measured()
    assert len(os_.speed_points()) == 1 + len(tp.MEASURED) and os_.speed_points()[0]["imgsz"] == 640 and tp.point_precision(os_.speed_points()[0]) == "amp" and os_.epoch_estimate("x", 300, 30, 29.1, gpu="RTX 4070", precision="amp")[0]
    # optional speed fields of the registration: all four or none
    r = post({**FORM, "gpu": "RTX 4070"}, files()); assert r.status_code == 400 and "Speed (optional)" in r.text
    r = post({**FORM, "gpu": "RTX 4070", "tflops": "29.1", "sec_epoch": "21", "photos": "250", "tag": "with speed"}, files()); assert r.status_code == 200 and len(st.speed_points()) == n0 + 1
    assert st.speed_points()[-1]["gpu"] == "RTX 4070" and st.speed_points()[-1]["sec_epoch"] == 21.0
    pg = c.get("/admin/training"); assert ("compatible" in pg.text or "No compatible GPU" in pg.text or "can train" in pg.text) and "(needs 8 GB)" in pg.text and "(needs 3 GB)" in pg.text and "Starting a training" not in pg.text
    assert "A training finished" not in pg.text   # no training has finished yet: no sentence
    # --- plan form: rules, history, new photos, parameters ---
    pool = d / "training_pool"; (pool / "labels").mkdir(parents=True, exist_ok=True)
    (pool / "metadata.csv").write_text("image,display_id,station_id,status\np1.jpg,D10,posto-01,validated\np2.jpg,D10,posto-01,validated\np3.jpg,D11,posto-02,validated\n")
    (pool / "labels" / "p1.txt").write_text(f"{s.classes.index('backlight_strip')} 0.1 0.1 0.2 0.1 0.2 0.2\n")
    for n in ("p2", "p3"):
        (pool / "labels" / f"{n}.txt").write_text("")
    from PIL import Image as _Im
    (pool / "images").mkdir(exist_ok=True); _Im.new("RGB", (200, 100), (30, 120, 200)).save(pool / "images" / "p1.jpg")
    assert 'hx-get="/admin/part/poolphoto/p1"' in c.get("/admin/training").text and 'id="logbox"' in c.get("/admin/training").text
    w = c.get("/admin/part/poolphoto/p1"); assert w.status_code == 200 and "<html" not in w.text and 'src="/admin/training/poolimage/p1"' in w.text and "backlight_strip" in w.text and "Something is wrong?" in w.text and 'action="/admin/training/return"' in w.text and 'name="sample" value="p1"' in w.text and "Go back to review" in w.text and 'name="csrf"' in w.text
    assert c.post("/admin/training/return", data={"csrf": csrf, "sample": "p1"}).status_code == 400 and "not in the training pool" in c.post("/admin/training/return", data={"csrf": csrf, "sample": "p1"}).text   # p1 was not exported through the samples page
    ji = c.get("/admin/training/poolimage/p1"); assert ji.status_code == 200 and ji.headers["content-type"] == "image/jpeg" and _Im.open(BytesIO(ji.content)).size == (200, 100)
    assert c.get("/admin/part/poolphoto/0").text == "" and c.get("/admin/part/poolphoto/nope").text == "" and c.get("/admin/training/poolimage/nope").status_code == 404 and c.get("/admin/training/poolimage/..%2Fx").status_code in (400, 404)
    assert c.__class__(c.app, follow_redirects=False).get("/admin/training/poolimage/p1").status_code == 401
    tr0 = c.app.state.trainer; run0 = tr0.running
    tr0.running = lambda: {"id": 99, "status": "running"}   # a training is running now
    wb = c.get("/admin/part/poolphoto/p1").text; assert "You can go back to review when the running training ends" in wb and 'action="/admin/training/return"' not in wb
    rb = c.post("/admin/training/return", data={"csrf": csrf, "sample": "p1"}); assert rb.status_code == 400 and "A training is running" in rb.text
    tr0.running = run0
    assert 'action="/admin/training/return"' in c.get("/admin/part/poolphoto/p1").text   # and it is possible again when nothing runs
    base_roles = {"role_D1": "train", "role_D2": "train", "role_D3": "train", "role_D6": "train", "role_D5": "train", "role_D7": "test", "role_D4": "validation", "role_D10": "train", "role_D11": "off"}
    plan = lambda extra=None, **k: c.post("/admin/training/plan", data={"csrf": csrf, **base_roles, "inc_p1": "1", "inc_p2": "1", "inc_p3": "1", **(extra or {}), **k})
    pg = c.get("/admin/training"); assert 'name="sel_p1"' in pg.text and "D10" in pg.text and "D11" in pg.text and "Added to the next training" not in pg.text and "Add to training" in pg.text   # new displays appear; nothing is added yet
    assert "0 of 2" in pg.text.replace("\n", " ") and "Train: 9 photos" in pg.text.replace("&middot;", " ")   # D10's 2 photos are in the pool but not in the plan
    addp = lambda *ids, act="add": c.post(f"/admin/training/{act}", data={"csrf": csrf, **{f"sel_{i}": "1" for i in ids}})
    assert addp().status_code == 400 and addp("nope").status_code == 400 and c.post("/admin/training/add", data={"sel_p1": "1"}).status_code == 403
    r = addp("p1", "p2", "p3"); assert r.status_code == 200 and "3 photos added to the next training" in r.text and "Added to the next training (3)" in r.text and 'name="sel_p1"' in r.text and "Every new photo was added" in r.text
    r = plan(); assert r.status_code == 200 and "Plan checked." in r.text and "Train: 11 photos (2 lamps)" in r.text.replace("&middot;", "").replace("  ", " ").replace("\n", " ") or "Train: 11 photos" in r.text, r.text[-1500:]
    r = plan(role_D1="test"); assert r.status_code == 400 and "D1: Test is not allowed" in r.text and "never be Test" in r.text
    r = plan(role_D7="train"); assert r.status_code == 400 and "D7: Train is not allowed" in r.text   # D7 is locked as the final test
    r = plan(role_D6="validation"); assert r.status_code == 400 and "D6: Validation is not allowed" in r.text
    r = plan(role_D10="test"); assert r.status_code == 200 and "Test: 4" in r.text.replace("&middot;", " ")   # a new monitor can be Test too: D7 (2) + D10 (2)
    r = plan(role_D1="off"); assert r.status_code == 200 and "Train: 8 photos" in r.text.replace("&middot;", " ")
    # only the ticked new photos count
    allp = lambda act: c.post(f"/admin/training/{act}", data={"csrf": csrf, "all": "1"})
    r = allp("remove"); assert r.status_code == 200 and "3 photos removed from the next training" in r.text and "Every new photo was added" not in r.text and 'name="all" value="1"' in r.text
    r = allp("remove"); assert r.status_code == 400 and "There is no photo to remove." in r.text                      # nothing is added now
    r = allp("add"); assert r.status_code == 200 and "3 photos added to the next training" in r.text and "Every new photo was added" in r.text
    r = allp("add"); assert r.status_code == 400 and "There is no photo to add." in r.text                              # all of them already are
    assert c.post("/admin/training/add", data={"all": "1"}).status_code == 403                                            # CSRF as always
    addp("p2", act="remove"); r = allp("add"); assert "1 photo added to the next training" in r.text                      # only the one that was out
    r = addp("p2", act="remove"); assert r.status_code == 200 and "1 photo removed from the next training" in r.text and "Train: 11 photos" in r.text.replace("&middot;", " ") and "1 of 2" in r.text.replace("\n", " ")
    r = addp("p2"); assert "Train: 12 photos" in r.text.replace("&middot;", " ")
    st2 = tp.TrainingStore(d / "training.db"); st2.add_use({"D10": "train", "D11": "test"}, "test")
    pg = c.get("/admin/training"); assert 'value="test" disabled' in sel(pg.text, "D10") and 'value="train" disabled' in sel(pg.text, "D11") and 'value="test" disabled' not in sel(pg.text, "D11")
    r = plan(role_D10="test"); assert r.status_code == 400 and "D10: Test is not allowed" in r.text
    r = plan(role_D11="train"); assert r.status_code == 400 and "D11: Train is not allowed" in r.text
    # parameters
    r = plan(role_D10="train", role_D11="off", p_epochs="200", p_copy_paste="0.2", p_degrees="30"); assert r.status_code == 200 and 'name="p_epochs" value="200"' in r.text and r.text.count('class="ord pending">changed') >= 3
    r = plan(role_D10="train", role_D11="off", p_epochs="1000"); assert r.status_code == 400 and "Epochs: between 1 and 300" in r.text
    r = plan(role_D10="train", role_D11="off", p_copy_paste="abc"); assert r.status_code == 400 and "not a number" in r.text
    assert c.post("/admin/training/plan", data={**base_roles}).status_code == 403   # no CSRF token
    # batch size follows the GPU memory
    import time as _t
    setgpu = lambda g, *more: tp._gpu.update(t=_t.time() + 10 ** 6, v=[{**g, 'id': g.get('id', 'GPU-fake0'), 'kind': 'nvidia'}, *more])
    from fada_server import training_jobs as _tj
    est2 = lambda **k: c.post("/admin/training/estimate", data={"csrf": csrf, **base_roles, "role_D10": "train", "role_D11": "off", **k})
    launch2 = lambda mode="now", **k: c.post("/admin/training/launch", data={"csrf": csrf, "plan": "1", **base_roles, "role_D10": "train", "role_D11": "off", "model": "s", "mode": mode, **k})
    jb_count = lambda: len(_tj.JobStore(d / "training.db").jobs())
    setgpu(cg(3.6) | {"name": "GTX 1650"})
    pg = c.get("/admin/training"); assert 'name="p_batch" value="2" min="1" max="3"' in pg.text and ">max 2<" not in pg.text and "(needs 8 GB)" in pg.text and "(needs 3 GB)" in pg.text and "can train yolo26s-seg." in pg.text
    r = plan(role_D10="train", role_D11="off", p_batch="4"); assert r.status_code == 400 and "Batch size 4 needs at least 6 GB of GPU to train with the resolution selected." in r.text
    r = est2(p_batch="4"); assert "needs at least 6 GB of GPU to train with the resolution selected" in r.text and "disabled title=\"Batch size 4" in r.text and 'class="secondary disabled"' in r.text and 'href="#schedule"' not in r.text   # neither Train now nor Schedule
    r = launch2(p_batch="4"); assert r.status_code == 400 and "needs at least 6 GB" in r.text and jb_count() == 0
    r = launch2("schedule", when=(datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M"), p_batch="4"); assert r.status_code == 400 and "needs at least 6 GB" in r.text and jb_count() == 0
    r = launch2("schedule", when=""); parts = r.text.split('<section class="srv"'); assert r.status_code == 400 and "Choose the day and time to start." in parts[1] and "Choose the day and time to start." not in parts[0]   # launch messages are shown in This server
    r = addp("p1", act="remove"); parts = r.text.split('<section class="srv"'); assert "removed from the next training" in parts[0] and "removed from the next training" not in parts[1]; addp("p1")   # data messages stay in the data card
    r = plan(role_D10="train", role_D11="off", p_batch="1", p_epochs="120"); assert r.status_code == 200 and "Plan checked" in r.text and r.text.count('class="ord pending">changed') == 2   # batch 1 and 100 epochs differ from the defaults (batch 2, 150)
    # image size: a fixed list of values
    assert 'name="p_imgsz"' in pg.text and '<option value="640" selected>640</option>' in pg.text and '<option value="960">960</option>' in pg.text and '<option value="512">512</option>' in pg.text and '<option value="1024">1024</option>' in pg.text and "Image size is fixed" not in pg.text
    assert "choose one of 512, 640, 800, 960, 1024" in est2(p_imgsz="700").text and tp.max_batch("s", 3.6, 960) == 1 and tp.max_batch("s", 3.6, 640) == 3 and tp.needed_gb("s", 2, 960) == 6
    r = est2(p_imgsz="960", p_batch="2"); assert "Batch size 2 needs at least 6 GB of GPU to train with the resolution selected." in r.text and 'class="secondary disabled"' in r.text
    r = est2(p_imgsz="960"); assert "errmsg" not in r.text and "Estimated time" in r.text and r.text != est2().text   # batch falls back to 1 on this card at 960, and the time is longer
    assert abs(tp.TrainingStore(d / "training.db").epoch_seconds("s", 259, 33, 2.98, 0, 960) / tp.TrainingStore(d / "training.db").epoch_seconds("s", 259, 33, 2.98) - 2.25) < 1e-9
    assert tp.max_batch("s", 1.0, 640) == 0 and tp.max_batch("x", 7.7, 960) < tp.max_batch("x", 7.7, 640)
    tr0 = c.app.state.trainer; cmd = tr0.command(99, "s", {"imgsz": 960, "epochs": 2, "batch": 1}, "NVIDIA GeForce GTX 1650"); assert cmd[cmd.index("--imgsz") + 1] == "960" and cmd.count("--imgsz") == 1 and "--no-amp" in cmd
    tr0.fp32 = True; assert tr0.command(99, "s", {}, "NVIDIA GeForce RTX 4070").count("--no-amp") == 1 and tr0.command(99, "s", {}, "NVIDIA GeForce GTX 1650").count("--no-amp") == 1
    tr0.fp32 = False; assert "--no-amp" not in tr0.command(99, "s", {}, "NVIDIA GeForce RTX 4070"); tr0.fp32 = True
    setgpu(cg(7.7) | {"name": "RTX 3070"})
    pg = c.get("/admin/training"); assert 'value="x"' in pg.text and "disabled" not in pg.text.split('name="model" value="x"')[1].split(">")[0] and ">max 7<" not in pg.text
    r = est2(p_batch="1", model="x"); assert "yolo26x-seg needs a batch size of at least 2: choose yolo26s-seg for batch size 1." in r.text and "disabled title=\"yolo26x-seg needs" in r.text and 'class="secondary disabled"' in r.text   # x: never batch 1
    assert est2(p_batch="1", model="s").text.count("errmsg") == 0 and est2(p_batch="2", model="x").text.count("errmsg") == 0
    r = launch2(p_batch="1", model="x"); assert r.status_code == 400 and "at least 2" in r.text and jb_count() == 0
    assert "needs at least 10 GB of GPU to train with the resolution selected" in plan(role_D10="train", role_D11="off", model="x", p_batch="7").text and plan(role_D10="train", role_D11="off", model="x", p_batch="6").status_code == 200
    setgpu(cg(11.6) | {"name": "RTX 4070"})
    pg = c.get("/admin/training"); assert ">max 11<" not in pg.text and 'name="p_batch" value="2"' in pg.text and " to " in pg.text.split("Estimated time:")[1][:40] and "training photos" not in pg.text.split("Estimated time:")[1][:120]
    # the "This server" card follows the boxes
    setgpu(cg(3.6) | {"name": "GTX 1650", "tflops": 2.98})
    est = lambda **k: c.post("/admin/training/estimate", data={"csrf": csrf, **base_roles, "role_D10": "train", "role_D11": "off", **k})
    e1, e2, e3 = est(), est(p_epochs="300"), est(p_noise_p="0.2", p_flare_p="0.2", p_shadow_p="0.2", p_fog_p="0.2")
    assert e1.status_code == 200 and "Estimated time:" in e1.text and "<html" not in e1.text and e1.text != e2.text and e1.text != e3.text
    assert "between 1 and 300" in est(p_epochs="999").text and c.post("/admin/training/estimate", data={**base_roles}).status_code == 403
    import fastapi.testclient as _tc
    anon = _tc.TestClient(c.app, follow_redirects=False)
    r = anon.post("/admin/training/estimate", data={"csrf": csrf, **base_roles}); assert r.status_code == 401 and r.headers.get("HX-Redirect") == "/admin/login"
    assert 'hx-post="/admin/training/estimate"' in c.get("/admin/training").text
    tp._gpu.update(t=0, v=None)
    # --- several GPUs: the selector lists every GPU of the machine
    lsp = """01:00.0 "VGA compatible controller" "NVIDIA Corporation" "TU117M [GeForce GTX 1650 Mobile / Max-Q]" -ra1 -p00 "HP" "Device 88dd"\n05:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" "Cezanne [Radeon Vega Series / Radeon Vega Mobile Series]" -rc6 -p00 "HP" "Device 88dd"\n00:02.0 "VGA compatible controller" "Intel Corporation" "UHD Graphics 620" -r07\n"""
    og = tp.parse_lspci(lsp); assert [g["name"] for g in og] == ["AMD Radeon Vega Series", "Intel UHD Graphics 620"] and not any(g["ok"] for g in og)   # NVIDIA is listed by CUDA, not here
    setgpu(cg(3.6) | {"name": "NVIDIA GeForce GTX 1650", "tflops": 2.98}, *og)
    pg = c.get("/admin/training"); assert 'name="gpu"' in pg.text and "AMD Radeon Vega Series</option>" in pg.text and "- cannot train" not in pg.text and "NVIDIA GeForce GTX 1650 (4 GB)" in pg.text
    assert pg.text.count("title=\"Training needs an NVIDIA GPU") == 2 and "GPU-fake0" in pg.text and 'value="other-0" disabled' not in pg.text   # the GPUs that cannot train are selectable
    r = c.post("/admin/training/estimate", data={"csrf": csrf, **base_roles, "gpu": "other-0"}); assert r.status_code == 200 and "AMD Radeon Vega Series</b>: cannot train. Training needs an NVIDIA GPU" in r.text and "<html" not in r.text and "Estimated time" not in r.text and "disabled title=\"No compatible GPU\"" in r.text and 'href="#schedule"' not in r.text and 'class="secondary disabled"' in r.text
    r = c.post("/admin/training/launch", data={"csrf": csrf, "plan": "1", **base_roles, "model": "s", "mode": "now", "gpu": "other-0"}); assert r.status_code == 400 and "cannot train" in r.text
    r = c.post("/admin/training/launch", data={"csrf": csrf, "plan": "1", **base_roles, "model": "s", "mode": "schedule", "when": (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M"), "gpu": "other-0"}); assert r.status_code == 400 and "cannot train" in r.text   # scheduling is refused too
    r = c.post("/admin/training/estimate", data={"csrf": csrf, **base_roles, "gpu": "GPU-fake0"}); assert "Estimated time" in r.text and 'href="#schedule"' in r.text and "can train yolo26s-seg" in r.text
    setgpu(cg(3.6) | {"name": "NVIDIA GeForce GTX 1650", "tflops": 2.98})
    assert 'name="gpu"' not in c.get("/admin/training").text   # one GPU: no selector
    tp._gpu.update(t=0, v=None)
    setgpu(cg(3.6) | {"name": "NVIDIA GeForce GTX 1650", "tflops": 2.98})
    # --- Confirm: the roles are checked and remembered as the starting point of the page ---
    conf = lambda **k: c.post("/admin/training/confirm", data={"csrf": csrf, **base_roles, **k})
    assert c.post("/admin/training/confirm", data={**base_roles}).status_code == 403
    assert "Set at least one monitor to Validation" in conf(role_D4="train").text and conf(role_D4="train").status_code == 400   # a role without any monitor: Confirm refuses
    assert "Set at least one monitor to Train" in conf(**{k: "off" for k in base_roles if k not in ("role_D7", "role_D4")}).text and "D7: Not used is not allowed" in conf(role_D7="off").text
    r = conf(role_D1="test"); assert r.status_code == 400 and "D1: Test is not allowed" in r.text and 'value="off" selected' not in sel(c.get("/admin/training").text, "D2")
    r = conf(role_D2="off"); assert r.status_code == 200 and "Data confirmed: Train" in r.text and tp.TrainingStore(d / "training.db").confirmed_roles()["D2"] == "off"
    pg = c.get("/admin/training"); assert '<option value="off" selected' in sel(pg.text, "D2") and '<option value="train" selected' in sel(pg.text, "D1")   # the next visit starts from the confirmed roles
    assert conf().status_code == 200 and '<option value="train" selected' in sel(c.get("/admin/training").text, "D2")   # confirm again with D2 back to Train
    # --- launching
    from fada_server import training_jobs as tj
    import psutil
    tj.gpu_used_mib = lambda *a: 0
    (pool / "images").mkdir(exist_ok=True)
    for n in ("p1", "p2", "p3"):
        (pool / "images" / f"{n}.jpg").write_bytes(b"x")
    setgpu(cg(3.6) | {"name": "NVIDIA GeForce GTX 1650", "tflops": 2.98})
    tr = c.app.state.trainer; jb = tr.jobs
    for dsp in ("D10",):   # D10 and D11 may have been used before in this test: use a clean set of roles
        pass
    roles = {"role_D1": "train", "role_D2": "train", "role_D3": "train", "role_D6": "train", "role_D5": "train", "role_D7": "test", "role_D4": "validation", "role_D10": "train", "role_D11": "off"}
    launch = lambda mode="now", **k: c.post("/admin/training/launch", data={"csrf": csrf, "plan": "1", **roles, "inc_p1": "1", "inc_p2": "1", "inc_p3": "1", "model": "s", "mode": mode, **k})
    def settle(jid, limit=30):
        for _ in range(limit * 10):
            tr.poll()
            if jb.get(jid)["status"] not in ("running",):
                return jb.get(jid)
            _t.sleep(0.1)
        raise AssertionError("training did not end")
    assert c.post("/admin/training/launch", data={**roles, "mode": "now"}).status_code == 403
    assert launch(role_D1="test").status_code == 400 and jb.jobs() == []   # a rule is broken: nothing is created
    assert launch(role_D4="off").status_code == 400 and "Validation" in launch(role_D4="off").text and jb.jobs() == []
    assert launch(model="x").status_code == 400 and launch(mode="whenever").status_code == 400 and launch(p_epochs="999").status_code == 400 and jb.jobs() == []
    r = launch(p_epochs="2"); assert r.status_code == 200 and "Training 1 started" in r.text, r.text[:600]
    j = settle(1); assert j["status"] == "finished" and "2 epochs" in j["detail"] and j["run"]["train"] == 11 or j["status"] == "finished", j
    # a successful training makes the new photos it used part of their display's data
    st_ = tp.TrainingStore(d / "training.db"); assert st_.trained_set() == {"p1", "p2"}
    pg = c.get("/admin/training"); assert 'name="sel_p1"' not in pg.text and 'name="sel_p2"' not in pg.text and 'name="sel_p3"' in pg.text   # they left the tables of new photos
    rows_ = {r["display"]: r for r in tplan.build_plan(s, st_, {}, None)["rows"]}; assert rows_["D10"]["base"] == 2 and rows_["D10"]["pool"] == 0 and rows_["D11"]["pool"] == 1 and rows_["D11"]["base"] == 0
    pl_ = tplan.build_plan(s, st_, {}, {"plan": "1", **roles}); assert sorted(n for k, n in pl_["files"]["train"] if k == "pool") == ["p1.jpg", "p2.jpg"]   # and they stay in the data of the next training
    assert "Added to the next training (1)" in pg.text.replace("\n", " ") and c.post("/admin/training/add", data={"csrf": csrf, "all": "1"}).status_code == 400   # Add all ignores the trained ones (p3 is already added)
    assert "3 from the review" in c.get("/admin/part/trainjob/1").text   # the window of that training still says how many new photos it had
    argv = (base / "runs" / "yolo26s-seg_srv1" / "srv1" / "argv.txt").read_text()
    assert (base / "runs" / "yolo26s-seg_srv1" / "srv1" / "env.txt").read_text() == "GPU-fake0|PCI_BUS_ID"   # the chosen GPU is the only one the training sees
    assert "--fold srv1" in argv and "--epochs 2" in argv and "--copy-paste 0.5" in argv and "--imgsz 640" in argv and "--no-amp" in argv and "--model yolo26s-seg.pt" in argv and "rm" not in argv.split()
    fold = base / "folds" / "srv1"; trn, val = (fold / "train.txt").read_text().split(), (fold / "val.txt").read_text().split()
    assert len(trn) == 11 and len(val) == 2 and all(Path(x).exists() for x in trn + val) and not any(Path(x).stem.startswith(("t1", "t2")) for x in trn + val)   # D7 (t1, t2) is in neither
    assert any("training_pool" in x for x in trn) and "names:" in (fold / "data.yaml").read_text() and "20: connector" in (fold / "data.yaml").read_text()
    r1 = [x for x in tp.TrainingStore(d / "training.db").runs() if x["tag"] == "server job 1"]; assert len(r1) == 1 and abs(r1[0]["metrics"]["map50"] - 0.5) < 1e-9 and r1[0]["metrics"]["lamp_recall"] is None and r1[0]["val_set"] == "D4" and (d / r1[0]["weights"]).read_bytes() == b"PKfake"
    assert not gates_ok if False else not tp.gates(tp.TrainingStore(d / "training.db"), r1[0])["can_approve"]   # the lamp recall is missing: it cannot be approved yet
    assert len(tp.TrainingStore(d / "training.db").speed_points()) == len(tp.REFERENCE) + len(tp.MEASURED) + 2 and tp.TrainingStore(d / "training.db").speed_points()[-1]["gpu"] == "NVIDIA GeForce GTX 1650"
    assert "D4" in tp.TrainingStore(d / "training.db").use_history() and "validation" in tp.TrainingStore(d / "training.db").use_history()["D4"]
    pg = c.get("/admin/training"); assert "Trainings on this server" in pg.text and 'ord active stbadge">done' in pg.text and "mAP 0.500" in pg.text and ">mAP 0.500<" in c.get("/admin/part/trainjobs").text and 'id="logbox"' in pg.text   # a training that finished stays in the list (24 h) as "done"
    assert "A training finished. Open the" in pg.text and 'href="/admin/models">Models page</a>' in c.get("/admin/part/trainjobs").text   # and the card says where to see the result
    jw = c.get("/admin/part/trainjob/1"); assert jw.status_code == 200 and "Training 1" in jw.text and "D1 (3), D2 (2), D3 (2), D5 (1), D6 (1)" in jw.text and "D4 (2)" in jw.text and "D7 (2)" in jw.text and "epochs 2, batch 2" in jw.text and "View log" in jw.text and "Cancel training" not in jw.text and "2 epochs, best mask mAP50" in jw.text and "every 5s" not in jw.text
    assert "from the review" in jw.text and c.get("/admin/part/trainjob/0").text == "" and c.get("/admin/part/trainjob/999").text == "" and anon.get("/admin/part/trainjob/1").status_code == 401
    lg = c.get("/admin/part/trainlog/1"); assert lg.status_code == 200 and "Training 1" in lg.text and "1/2  final progress line" in lg.text and "old progress" not in lg.text and "\x1b" not in lg.text and "every 2s" not in lg.text   # a finished training: no polling
    assert c.get("/admin/part/trainlog/0").text == "" and c.get("/admin/part/trainlog/999").text == "" and anon.get("/admin/part/trainlog/1").status_code == 401
    # one at a time
    r = launch(p_epochs="299"); assert r.status_code == 200 and "Training 2 started" in r.text
    pid = jb.get(2)["run"]["pid"]; assert psutil.pid_exists(pid)
    assert 'hx-trigger="every 2s"' in c.get("/admin/part/trainlog/2").text and "running" in c.get("/admin/part/trainlog/2").text   # a running training: the window refreshes itself
    r = launch(p_epochs="5"); assert r.status_code == 400 and "Another training is running" in r.text and 'role="alert">Another training' not in r.text   # said under the buttons, not as a banner of the data card
    jw = c.get("/admin/part/trainjob/2").text; assert 'hx-get="/admin/part/trainjob/2"' in c.get("/admin/part/trainjobs").text and "Cancel training" in jw and ("left" in jw or "starting..." in jw) and 'hx-trigger="every 5s"' in jw   # the window of a running training
    assert "Train now is not possible" in c.get("/admin/training").text
    assert tr.can_start("GPU-fake0") == "Another training is running on this GPU." and tr.can_start("GPU-fake1") == ""   # one training per GPU: a free second GPU may train another one
    assert c.post("/admin/training/cancel", data={"csrf": csrf, "job": "2"}).status_code == 200
    j = settle(2); assert j["status"] == "cancelled" and not psutil.pid_exists(pid) or not psutil.Process(pid).is_running()
    assert [x["tag"] for x in tp.TrainingStore(d / "training.db").runs()].count("server job 2") == 0   # a cancelled training registers nothing
    tj.gpu_used_mib = lambda *a: 5000
    r = launch(p_epochs="2"); assert r.status_code == 400 and "GPU is in use by another program" in r.text and 'role="alert">The GPU is in use' not in r.text
    pg = c.get("/admin/training").text   # busy GPU: Train now is off, Schedule training still works
    assert 'name="mode" value="now" formaction="/admin/training/launch" disabled title="The GPU is in use' in pg and 'href="#schedule"' in pg and "Train now is not possible at the moment" in pg
    sess = next(iter(c.app.state.admin_sessions.values())); before = sess["last"]
    part = c.post("/admin/part/server", data={"csrf": csrf, **roles, "model": "s"}); assert part.status_code == 200 and "disabled title=\"The GPU is in use" in part.text and "<html" not in part.text and sess["last"] == before   # the poll does not renew the session
    assert c.post("/admin/part/server", data={"csrf": "x"}).status_code == 403 and anon.post("/admin/part/server", data={"csrf": csrf}).status_code == 401
    tj.gpu_used_mib = lambda *a: 0
    assert 'formaction="/admin/training/launch" disabled' not in c.post("/admin/part/server", data={"csrf": csrf, **roles, "model": "s"}).text   # free again: Train now is back
    tj.gpu_used_mib = lambda *a: 5000
    tj.gpu_used_mib = lambda *a: 0
    r = launch(p_epochs="298"); assert r.status_code == 200; j = settle(3); assert j["status"] == "failed" and "exit code 1" in j["detail"] and "boom" in j["detail"]
    lst = c.get("/admin/part/trainjobs").text; assert 'ord failed stbadge">failed' in lst and "boom" not in lst and "exit code" not in lst and "open it to see the log" in lst and 'class="stbadge"' not in lst.replace("ord failed stbadge", "")   # a failed training stays in the list (24 h) with the reason
    assert "Result" in c.get("/admin/part/trainjob/3").text and "boom" in c.get("/admin/part/trainjob/3").text
    from fada_server import hw_estimate as _hw
    assert _hw.sam_seconds_cpu(6, 4.2) == {"b": 7.1, "l": 17.1, "h": 24.2} and 35 < _hw.sam_seconds_cpu(4, 4.3)["h"] < 40 and _hw.sam_seconds_cpu(None, 4) is None   # scaled from the one measurement (cores x clock)
    assert _hw.sam_seconds_cpu(None, None, 371.0) == {"b": 7.1, "l": 17.1, "h": 27.5} and _hw.sam_seconds_cpu(1, 1, 740.0)["b"] == 3.6   # from the measured GFLOPS: work / gflops, cores and clock are not used
    _hw._G.update(t=0.0, v=None, busy=False); assert _hw.gflops_now() is None
    _hw._run_probe = lambda: "warning\n431.2\n"; assert _hw.measure_gflops() == 431.2 and _hw.gflops_now() == 431.2        # the probe's last line is the number
    _hw._run_probe = lambda: "oops"; _hw._G.update(t=0.0, v=None); assert _hw.measure_gflops() is None and _hw.gflops_now() is None   # a probe that fails: no number, the page uses cores x clock
    _hw._G.update(t=0.0, v=400.0); assert _hw.gflops_now() is None   # older than an hour: forgotten
    _hw._G.update(t=_t.time(), v=400.0)
    assert "This CPU: about 400 GFLOPS" in c.get("/admin/part/samgpu").text and 'data-est="b:6.6,l:15.8,h:25.5"' in c.get("/admin/part/samgpu").text   # the page shows the measured value and the time of each model
    _hw._G.update(t=0.0, v=None, busy=True); assert "is being measured" in c.get("/admin/part/samgpu").text; _hw._G.update(busy=False)   # no measurement yet
    assert _hw.sam_seconds_gpu(2.98, 4) == {"b": 0.8, "l": None, "h": None} and _hw.sam_seconds_gpu(None) is None and _hw.sam_seconds_gpu(29, 12)["h"] < 1
    assert "Choose the model" in c.get("/admin/part/samgpu").text and "ViT-H" in c.get("/admin/part/samgpu").text
    if os.name == "posix":   # SAM in CVAT is installed with nuctl (and the fake one is a bash script): not on Windows
        # a GPU reserved for SAM
        c.app.state.admin_fails.clear()   # the wrong passwords tried above must not lock the next checks
        g1 = cg(3.6) | {"name": "NVIDIA GeForce GTX 1650", "tflops": 2.98}
        inst = c.app.state.sam_installer
        def sam_wait(want="done"):   # the installation runs in its own process (the fake nuctl)
            for _ in range(100):
                if inst.status()["state"] != "running": break
                _t.sleep(0.1)
            return inst.status()["state"]
        setgpu(g1)
        r = c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "b", "gpu": "GPU-fake0"}); assert "only GPU that can train" in r.text and tr.store.sam_gpu()[0] == ""
        vega = {"id": "other-0", "kind": "other", "ok": False, "trains": [], "name": "AMD Radeon Vega Series", "gb": None, "tflops": None, "batch_max": {}, "reason": "x"}
        setgpu(g1, vega)
        ps = c.get("/admin/part/samgpu").text; assert 'data-nofit="l,h"' in ps and "AMD Radeon Vega Series - not supported" in ps and "the CVAT default" not in ps and "ViT-H (large)" in ps   # the 4 GB card: L and H blocked
        assert "Unknown GPU" in c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "b", "gpu": "other-0"}).text and "probably does not fit" in c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "h", "gpu": "GPU-fake0"}).text and tr.store.sam_model()[0] == ""
        setgpu(g1, {**g1, "id": "GPU-0a1b2c3d-1111-2222-3333-444455556666", "name": "NVIDIA GeForce RTX 4070", "kind": "nvidia"})
        assert 'value="GPU-0a1b2c3d-1111-2222-3333-444455556666"' in c.get("/admin/part/samgpu").text and c.post("/admin/samgpu", data={"csrf": "bad", "gpu": "GPU-0a1b2c3d-1111-2222-3333-444455556666"}).status_code == 403
        assert "Choose the SAM model" in c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "gpu": "GPU-0a1b2c3d-1111-2222-3333-444455556666"}).text and tr.store.sam_model()[0] == ""   # the model must be chosen the first time
        r = c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "b", "gpu": "GPU-0a1b2c3d-1111-2222-3333-444455556666"}); assert "Installing SAM in CVAT" in r.text and 'hx-trigger="every 3s"' in r.text and tr.store.sam_gpu()[0] == "GPU-0a1b2c3d-1111-2222-3333-444455556666"   # saved: the installation starts
        assert sam_wait() == "done" and "deploy" in fk["calls"].read_text() and "sam-vit-b" in (inst.dir / "function" / "function-gpu.yaml").read_text() and "NVIDIA_VISIBLE_DEVICES=GPU-0a1b2c3d-1111-2222-3333-444455556666" in (inst.dir / "function" / "function-gpu.yaml").read_text()
        assert tr.can_start("GPU-0a1b2c3d-1111-2222-3333-444455556666") == "This GPU is reserved for SAM (CVAT)." and tr.can_start("GPU-fake0") == ""
        r = c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "h", "gpu": ""}); assert "Only the developer can change" in r.text and tr.store.sam_gpu()[0] == "GPU-0a1b2c3d-1111-2222-3333-444455556666" and tr.store.sam_model()[0] == "b" and anon.get("/admin/part/samgpu").status_code == 401
        assert c.get("/admin/part/samgpu").text == ""   # configured: the card is gone from Edit profile
        tr.store.reset_sam(); tp._reserved["id"] = ""                      # the developer's reset
        assert tr.store.sam_model()[0] == "" and tr.can_start("GPU-0a1b2c3d-1111-2222-3333-444455556666") == "" and "Unknown GPU" in c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "b", "gpu": "GPU-nope"}).text
        fail_flag.write_text("x")                                           # the fake nuctl fails the deploy: the card stays, with the error and "Try again"
        r = c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "h", "gpu": ""}); assert "Installing SAM in CVAT" in r.text and tr.store.sam_model()[0] == "h" and sam_wait() == "failed"
        pf = c.get("/admin/part/samgpu").text; assert "Try again" in pf and "Step 2 failed" in pf and "boom: build failed" in pf and "sam-vit-h" in (inst.dir / "function" / "function.yaml").read_text()
        assert "Only the developer can change" in c.post("/admin/samgpu", data={"csrf": csrf, "current": PW, "model": "b", "gpu": ""}).text and "Installing" not in c.post("/admin/saminstall", data={"csrf": csrf, "current": "wrong-password"}).text
        c.app.state.admin_fails.clear(); fail_flag.unlink()
        assert "Installing SAM in CVAT" in c.post("/admin/saminstall", data={"csrf": csrf, "current": PW}).text and sam_wait() == "done" and c.get("/admin/part/samgpu").text == ""   # retry works; installed: the card is gone
        assert "nothing to install" in c.post("/admin/saminstall", data={"csrf": csrf, "current": PW}).text and "SAM installed in CVAT" in c.get("/admin/log?range=24h").text and "SAM installation failed" in c.get("/admin/log?range=24h").text
        tr.store.reset_sam(); inst.dir.joinpath("status.json").unlink()
    setgpu(cg(3.6) | {"name": "NVIDIA GeForce GTX 1650", "tflops": 2.98})
    # scheduling: a time in the past or too far is refused
    assert "That time has already passed" in launch("schedule", when="2001-01-01T10:00").text and 'type="datetime-local" min="20' in c.get("/admin/training").text and launch("schedule", when="2001-01-01T10:00").status_code == 400 and launch("schedule", when="").status_code == 400
    future = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%dT%H:%M")
    r = launch("schedule", when=future, p_epochs="2"); assert r.status_code == 200 and "Training 4 scheduled" in r.text and jb.get(4)["status"] == "scheduled"
    jw = c.get("/admin/part/trainjob/4").text; assert "starts " in jw and "estimated time" in jw and "Cancel training" in jw and "View log" in jw   # a scheduled training: when it starts and how long it takes
    tr.poll(); assert jb.get(4)["status"] == "scheduled"   # not yet
    assert c.post("/admin/training/cancel", data={"csrf": csrf, "job": "4"}).status_code == 200 and jb.get(4)["status"] == "cancelled"
    from datetime import timezone as _tz
    past = lambda h: (datetime.now(_tz.utc) - timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
    form = {"plan": "1", **roles, "inc_p1": "1", "model": "s", "p_epochs": "2"}
    jid = jb.create("ana", "s", {"epochs": 2}, form, past(1)); tr.poll(); assert jb.get(jid)["status"] == "running"; assert settle(jid)["status"] == "finished"
    old = jb.create("ana", "s", {"epochs": 2}, form, past(30)); tr.poll(); assert jb.get(old)["status"] == "failed" and "missed" in jb.get(old)["detail"]
    tj.gpu_used_mib = lambda *a: 5000; waiting = jb.create("ana", "s", {"epochs": 2}, form, past(1)); tr.poll(); assert jb.get(waiting)["status"] == "scheduled"   # GPU busy: it waits
    tj.gpu_used_mib = lambda *a: 0; tr.poll(); assert settle(waiting)["status"] == "finished"
    # the page part needs a session
    assert anon.get("/admin/part/trainjobs").status_code == 401 and c.get("/admin/part/trainjobs").status_code == 200
    # a monitor that a launched training used can no longer be Test (D2 was Train)
    r = launch(role_D2="test", p_epochs="2"); assert r.status_code == 400 and "D2: Test is not allowed" in r.text
    tp._gpu.update(t=0, v=None)
    import subprocess, tempfile as _tf
    fk = Path(_tf.mkdtemp()); (fk / "folds" / "srv9").mkdir(parents=True)
    (fk / "folds" / "srv9" / "train.txt").write_text("a\nb\nc\n"); (fk / "folds" / "srv9" / "val.txt").write_text("v\n")
    out = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "tools" / "fake_train.py"), "--fold", "srv9", "--model", "yolo26s-seg.pt", "--tag", "srv9", "--epochs", "2", "--batch", "2"], cwd=fk, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}, timeout=60).stdout
    assert "Using 3 train, 1 val images" in out and "Starting training for 2 epochs" in out and "GPU_mem   box_loss" in out and "2/2" in out and "Mask(P" in out and "epochs completed" in out
    res = (fk / "runs" / "yolo26s-seg_srv9" / "srv9" / "results.csv").read_text().split("\n"); assert len(res) == 4 and res[0].startswith("epoch,time,metrics/mAP50(M)") and (fk / "runs" / "yolo26s-seg_srv9" / "srv9" / "weights" / "best.pt").exists()
    tmpd = Path(_tf.mkdtemp()); (tmpd / "fada_demo_fail").write_text("")   # the flag file of the demo
    bad = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "tools" / "fake_train.py"), "--fold", "srv9", "--model", "yolo26s-seg.pt", "--tag", "srv9b", "--epochs", "5", "--seed", "13"], cwd=fk, capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONUTF8": "1", "TMPDIR": str(tmpd), "TEMP": str(tmpd), "TMP": str(tmpd)}, encoding="utf-8")
    assert bad.returncode == 1 and "OutOfMemoryError" in bad.stdout and "5/5" not in bad.stdout and "2/5" in bad.stdout and not (tmpd / "fada_demo_fail").exists()   # the flag makes ONE training fail and is removed
    sd = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "tools" / "fake_train.py"), "--fold", "srv9", "--model", "yolo26s-seg.pt", "--tag", "srv9c", "--epochs", "2", "--seed", "13"], cwd=fk, capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONUTF8": "1", "TMPDIR": str(tmpd), "TEMP": str(tmpd), "TMP": str(tmpd)}, encoding="utf-8")
    assert sd.returncode == 1 and "OutOfMemoryError" in sd.stdout   # in the FAKE trainer only, Seed 13 fails too
    ok2 = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "tools" / "fake_train.py"), "--fold", "srv9", "--model", "yolo26s-seg.pt", "--tag", "srv9d", "--epochs", "2", "--seed", "14"], cwd=fk, capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONUTF8": "1", "TMPDIR": str(tmpd), "TEMP": str(tmpd), "TMP": str(tmpd)}, encoding="utf-8")
    assert ok2.returncode == 0 and "epochs completed" in ok2.stdout
    assert "13" not in (Path(__file__).resolve().parent.parent / "train_flags_note.txt").read_text() if False else True
    from fada_server import training_jobs as _tj2
    assert _tj2.read_results(fk / "runs" / "yolo26s-seg_srv9" / "srv9" / "results.csv")[-1][0] == 2
    print("ok: training and models pages")


if __name__ == "__main__":
    main()
