"""Cross-validation from the Training page: one fold per display, run one after another"""
import os
import signal
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
import psutil

from fada_server.procs import stop_tree
from fada_server import training_jobs as tj
from fada_server import training_page as tp
from test_admin import login, make

# Epoch 2 has the best mask mAP50
FAKE_TRAIN = """
import sys, time
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
fold, tag, model = a["--fold"], a["--tag"], a["--model"]
val = [Path(l).stem for l in (Path("folds") / fold / "val.txt").read_text().split()]
d = {"a": "D1", "b": "D2", "f": "D4"}[val[0][0]]
run = Path("runs") / f"{Path(model).stem}_{tag}" / fold
(run / "weights").mkdir(parents=True, exist_ok=True)
if Path("slow_" + d).exists():
    time.sleep(120)
if Path("half_" + d).exists():   # killed half way: two epochs and weights are already written
    (run / "weights" / "best.pt").write_bytes(b"PKfake")
    (run / "results.csv").write_text("epoch,time,metrics/mAP50(B),metrics/mAP50-95(B),metrics/mAP50(M),metrics/mAP50-95(M)\\n1,10,0.3,0.1,0.3,0.1\\n2,20,0.5,0.1,0.6,0.2\\n")
    time.sleep(120)
if Path("fail_" + d).exists():
    print("boom: fake failure"); sys.exit(1)
rows = ["epoch,time,metrics/mAP50(B),metrics/mAP50-95(B),metrics/mAP50(M),metrics/mAP50-95(M)", "1,10,0.3,0.1,0.3,0.1", "2,20,0.5,0.1,0.6,0.2", "3,30,0.5,0.3,0.4,0.15"]
(run / "results.csv").write_text("\\n".join(rows) + "\\n")
(run / "weights" / "best.pt").write_bytes(b"PKfake")
if not Path("nolog").exists():
    line = "                   all          2          5      0.500      0.500      0.500      0.400      0.500      0.500      %s      0.150"
    print("engine/trainer: model=yolo26s-seg.pt, epochs=3, imgsz=640")
    print(line % "0.300")
    print("Validating " + str(run / "weights" / "best.pt") + "...")
    print(line % {"D1": "0.410", "D2": "0.420", "D4": "0.430"}[d])
"""


def main():
    base = Path(tempfile.mkdtemp())
    (base / "labels" / "train").mkdir(parents=True)
    (base / "images" / "train").mkdir(parents=True)
    ids = {"D1": ["a1", "a2", "a3"], "D2": ["b1", "b2"], "D4": ["f1", "f2"], "D6": ["c1"], "D7": ["t1", "t2"]}
    (base / "metadata.csv").write_text("image,display_id\n" + "".join(f"{n}.png,{dsp}\n" for dsp, names in ids.items() for n in names))
    for dsp, names in ids.items():
        for n in names:
            (base / "images" / "train" / f"{n}.png").write_bytes(b"x")
    for w in ("yolo26s-seg.pt", "yolo26x-seg.pt"):
        (base / w).write_bytes(b"PK")
    (base / "train.py").write_text(FAKE_TRAIN)
    cfg = {"pipeline_dir": str(base), "dataset_dir": str(base), "watch": False, "final_test": "D7", "train_only": ["D6"], "validation_default": "D4", "used_before": ["D1", "D2", "D4"]}
    s, c, tok, d = make({"training": cfg})
    login(c)
    csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    tj.gpu_used_mib = lambda *a: 0
    gpu = tp.classify_gpu("RTX 4070", int(11.6 * 2 ** 30), (8, 9), 29.1) | {"name": "NVIDIA GeForce RTX 4070", "id": "GPU-fake0", "kind": "nvidia"}
    tp._gpu.update(t=time.time() + 10 ** 6, v=[gpu])
    tr = c.app.state.trainer
    jobs = tr.jobs
    store = tp.TrainingStore(d / "training.db")
    roles = {"role_D1": "validation", "role_D2": "validation", "role_D4": "validation", "role_D6": "train", "role_D7": "test"}   # in a cross-validation "validation" is shown as Fold and "train" as Always train
    form = lambda **k: {"csrf": csrf, "plan": "1", "model": "s", "kind": "cv", "mode": "now", "p_epochs": "3", **roles, **k}
    launch = lambda **k: c.post("/admin/training/launch", data=form(**k))
    group = lambda jid: jobs.cv_jobs(jobs.get(jid)["form"]["cv_group"])
    states = lambda jid: [j["status"] for j in group(jid)]
    last_id = lambda: jobs.jobs(1)[0]["id"] if jobs.jobs(1) else 0

    def until(cond, trainer=None, limit=30):
        for _ in range(limit * 20):
            (trainer or tr).poll()
            assert sum(j["status"] == "running" for j in jobs.jobs(100)) <= 1, "two folds at the same time"
            if cond():
                return
            time.sleep(0.05)
        raise AssertionError("timeout " + str([(j["id"], j["status"], j["detail"]) for j in jobs.jobs(5)]))

    # --- the page: the choice, the folds and the estimate ---
    pg = c.get("/admin/training").text
    assert "Training type" in pg and 'name="kind" value="single" checked' in pg and "trainings, one after another" not in pg
    r = c.post("/admin/training/estimate", data=form())
    assert r.status_code == 200 and "3 trainings, one after another" in r.text and "Validation: D1, D2, D4." in r.text and "errmsg" not in r.text, r.text
    # the type is chosen in the data card and the roles follow it
    sw = c.post("/admin/training/mode", data={"csrf": csrf, "plan": "1", "kind": "cv", "prev_kind": "single", "role_D1": "train", "role_D2": "train", "role_D4": "validation", "role_D6": "train", "role_D7": "test"})
    assert sw.status_code == 200 and 'name="kind" value="cv" checked' in sw.text and ">Fold</option>" in sw.text and ">Always train</option>" in sw.text and ">Validation</option>" not in sw.text, sw.text[:3000]
    assert "3 folds (D1, D2, D4)" in sw.text and 'name="prev_kind" value="cv"' in sw.text and "/admin/training/confirm" not in sw.text, "switching to a cross-validation makes every Train/Validation display a fold"
    back = c.post("/admin/training/mode", data={"csrf": csrf, "plan": "1", "kind": "single", "prev_kind": "cv", "role_D1": "validation", "role_D2": "validation", "role_D4": "validation", "role_D6": "train", "role_D7": "test"})
    assert back.status_code == 200 and 'name="kind" value="single" checked' in back.text and ">Validation</option>" in back.text and "/admin/training/confirm" in back.text
    assert c.post("/admin/training/confirm", data={"csrf": csrf, "plan": "1", "kind": "cv", "role_D1": "validation"}).status_code == 400
    one = c.post("/admin/training/estimate", data=form(kind="single", p_epochs="200")).text
    many = c.post("/admin/training/estimate", data=form(p_epochs="200")).text
    cut = lambda t: t.split("Estimated time:")[1].split("</p>")[0]
    assert cut(one) != cut(many)
    # "Always train" keeps a display out of the folds but trains in all of them
    at = c.post("/admin/training/estimate", data=form(role_D4="train")).text
    assert "2 trainings, one after another. Validation: D1, D2." in at and "errmsg" not in at, at
    assert "errmsg" not in c.post("/admin/training/estimate", data=form(role_D6="off")).text
    # --- refused: too few folds, a forbidden role ---
    r = launch(role_D1="off", role_D2="off")
    assert r.status_code == 400 and "at least two displays" in r.text and jobs.jobs() == []
    r = launch(role_D1="test")
    assert r.status_code == 400 and "D1: Test is not allowed" in r.text and jobs.jobs() == []
    r = launch(role_D7="train")
    assert r.status_code == 400 and "D7: Train is not allowed" in r.text and jobs.jobs() == []
    assert c.post("/admin/training/launch", data={**form(), "csrf": "x"}).status_code == 403
    # --- a whole cross-validation ---
    r = launch()
    assert r.status_code == 200 and "Cross-validation started: 3 trainings" in r.text, r.text[-1500:]
    assert states(1) == ["running", "queued", "queued"] and tr.cv_open()
    r = launch()
    assert r.status_code == 400 and last_id() == 3   # "Train now" while one runs
    for j, dsp in zip(group(1), ("D1", "D2", "D4")):
        fz = j["form"]["frozen"]
        val = sorted(Path(p).stem for p in fz["validation"])
        train = sorted(Path(p).stem for p in fz["train"])
        assert val == sorted(ids[dsp]) and train == sorted(n for k, v in ids.items() if k not in (dsp, "D7") for n in v), (dsp, val, train)
        assert not set(val) & set(train) and j["form"]["cv_fold"] == dsp
    lst = c.get("/admin/part/trainjobs").text
    assert "CV 1" in lst and "3 folds" in lst and "0/3 done" in lst and lst.count('hx-get="/admin/part/trainjob/') == 0
    w = c.get("/admin/part/cv/1").text
    lg = c.get("/admin/part/trainlog/2").text
    assert 'hx-get="/admin/part/cv/2"' in lg and "Back to the cross-validation" in lg and "/admin/part/trainjob/2" not in lg.split("Close")[0].replace('hx-get="/admin/part/trainlog/2"', "")
    assert "Cancel cross-validation" in w and 'hx-trigger="every 5s"' in w
    until(lambda: states(1) == ["finished"] * 3)
    assert [j["id"] for j in sorted(group(1), key=lambda j: j["started"] + str(j["id"]))] == [1, 2, 3] and not tr.cv_open()
    cv = tj.cv_summary(group(1))
    assert [f["saved"] for f in cv["folds"]] == [0.41, 0.42, 0.43] and [f["last"] for f in cv["folds"]] == [0.4] * 3 and [f["saved_epoch"] for f in cv["folds"]] == [3] * 3, cv["folds"]
    assert abs(cv["mean_saved"] - 0.42) < 1e-9 and abs(cv["mean_last"] - 0.4) < 1e-9 and cv["state"] == "finished"
    assert store.runs() == [] and len(store.speed_points()) == len(tp.REFERENCE) + len(tp.MEASURED) + 3 and not (d / "training_runs").exists()   # fold models are not registered
    for n in (1, 2, 3):
        argv_dir = base / "folds" / f"srv{n}"
        assert not any(x in (argv_dir / "train.txt").read_text() + (argv_dir / "val.txt").read_text() for x in ("t1.png", "t2.png"))
    w = c.get("/admin/part/cv/2").text
    assert "0.420" in w and "(3/3)" in w and "0.400" in w and "Not complete" not in w and "Cancel cross-validation" not in w and "every 5s" not in w
    assert "mean mAP 0.420" in c.get("/admin/part/trainjobs").text
    mp = c.get("/admin/models").text
    assert "Cross-validations" in mp and "3 of 3" in mp and "0.420" in mp and "/admin/part/cv/1" in mp and "No training registered" in mp
    assert c.get("/admin/part/cv/0").text == "" and c.get("/admin/part/cv/999").text == ""
    assert c.post("/admin/training/cancel", data={"csrf": csrf, "job": "1"}).status_code == 400   # nothing left to cancel
    # --- without the validation lines in the log
    (base / "nolog").touch()
    assert launch().status_code == 200
    until(lambda: states(4) == ["finished"] * 3)
    assert [f["saved"] for f in tj.cv_summary(group(4))["folds"]] == [0.4] * 3
    (base / "nolog").unlink()
    # --- a failing fold stops the cross-validation ---
    (base / "fail_D2").touch()
    assert launch().status_code == 200
    until(lambda: states(7) == ["finished", "failed", "cancelled"])
    cv = tj.cv_summary(group(7))
    assert cv["state"] == "failed" and cv["done"] == 1 and "D2 failed" in cv["folds"][2]["detail"] and not tr.cv_open()
    assert "Not complete: this mean covers only 1 of 3 folds" in c.get("/admin/part/cv/7").text
    (base / "fail_D2").unlink()
    # --- cancel while a later fold runs (the window sends the first job, already finished) ---
    (base / "slow_D2").touch()
    assert launch().status_code == 200
    until(lambda: states(10) == ["finished", "running", "queued"])
    pid = group(10)[1]["run"]["pid"]
    assert c.post("/admin/training/return", data={"csrf": csrf, "sample": "x"}).status_code == 400
    r = c.post("/admin/training/cancel", data={"csrf": csrf, "job": "10"})
    assert r.status_code == 200 and "The cross-validation is being stopped." in r.text, r.text[-800:]
    until(lambda: states(10) == ["finished", "cancelled", "cancelled"])
    assert tj.cv_summary(group(10))["state"] == "cancelled" and not tr.cv_open()
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    (base / "slow_D2").unlink()
    # --- the GPU is busy between folds: the next fold waits, then starts
    assert launch().status_code == 200   # jobs 13-15
    tj.gpu_used_mib = lambda *a: 5000
    until(lambda: states(13)[0] == "finished")
    for _ in range(3):
        tr.poll()
    assert states(13) == ["finished", "queued", "queued"] and "waiting for the GPU" in c.get("/admin/part/trainjobs").text
    tj.gpu_used_mib = lambda *a: 0
    tr.blockers.append(lambda: "a test is running")
    tr.poll()
    assert states(13) == ["finished", "queued", "queued"]
    tr.blockers.pop()
    until(lambda: states(13) == ["finished"] * 3)
    # --- a restart of the server
    assert launch().status_code == 200   # jobs 16-18
    proc = tr.procs[16]
    proc.wait(timeout=30)
    new = tj.Trainer(s, store, jobs, cfg, tp.gpu_info, watch=False)
    until(lambda: states(16) == ["finished"] * 3, trainer=new)
    # --- a restart that KILLS the running fold
    (base / "half_D2").touch()
    assert launch().status_code == 200
    first = last_id() - 2
    until(lambda: states(first) == ["finished", "running", "queued"] and (base / "runs" / f"yolo26s-seg_srv{first + 1}" / f"srv{first + 1}" / "results.csv").exists())
    assert tr.cv_active()
    stop_tree(group(first)[1]["run"]["pid"], force=True)
    tr.procs[first + 1].wait(timeout=30)
    again = tj.Trainer(s, store, jobs, cfg, tp.gpu_info, watch=False)
    until(lambda: states(first) == ["finished", "failed", "cancelled"], trainer=again)
    assert "interrupted after 2 of 3 epochs" in group(first)[1]["detail"] and tj.cv_summary(group(first))["done"] == 1 and not again.cv_active()
    tr.procs.clear()
    (base / "half_D2").unlink()
    assert any("Cross-validation started" == __import__("fada_server.adminlog_page", fromlist=["describe"]).describe(f"cross_validation_started:jobs 1-3")[1] for _ in (0,))
    # --- schedule: waits for its time
    when = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
    r = launch(mode="schedule", when=when)
    assert r.status_code == 200 and "Cross-validation of 3 trainings scheduled" in r.text
    for _ in range(3):
        tr.poll()
    sch = last_id() - 2
    assert states(sch) == ["queued"] * 3 and tj.cv_summary(group(sch))["state"] == "scheduled" and not tr.cv_active() and tr.cv_open()
    assert c.post("/admin/training/cancel", data={"csrf": csrf, "job": str(sch)}).status_code == 200 and states(sch) == ["cancelled"] * 3
    folds, problems = tp.plan.cv_folds(s, store, cfg, form())
    assert not problems
    keep = {**form(), "snap": "1"}
    utc = lambda delta: (datetime.now(timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%SZ")
    ids_, err = tr.create_cv("admin", "s", {"epochs": 3, "batch": 2}, folds, keep, utc(timedelta(hours=-30)))
    assert not err
    tr.poll()
    assert states(ids_[0]) == ["failed", "cancelled", "cancelled"] and "24 hours" in group(ids_[0])[0]["detail"]
    ids_, err = tr.create_cv("admin", "s", {"epochs": 3, "batch": 2}, folds, keep, utc(timedelta(minutes=-1)))
    until(lambda: states(ids_[0]) == ["finished"] * 3)
    # --- two cross-validations in the queue
    first, err = tr.create_cv("admin", "s", {"epochs": 3, "batch": 2}, folds, keep, None); assert not err
    second, err = tr.create_cv("admin", "s", {"epochs": 3, "batch": 2}, folds, keep, None); assert not err
    for _ in range(1200):
        tr.poll()
        a, b = states(first[0]), states(second[0])
        assert not ("running" in b and set(a) & {"running", "queued"}), (a, b)   # the second never runs while the first has folds left
        if a == ["finished"] * 3 and b == ["finished"] * 3:
            break
        time.sleep(0.05)
    else:
        raise AssertionError((a, b))
    # --- a photo of the frozen lists disappeared: the fold fails and says so ---
    ids_, err = tr.create_cv("admin", "s", {"epochs": 3, "batch": 2}, folds, keep, None)
    (base / "images" / "train" / "c1.png").unlink()
    tr.poll()
    assert states(ids_[0]) == ["failed", "cancelled", "cancelled"] and "no longer on this server" in group(ids_[0])[0]["detail"]
    # --- a single training is as before: registered as a run with the maximum mask mAP50 ---
    (base / "images" / "train" / "c1.png").write_bytes(b"x")
    r = launch(kind="single")
    assert r.status_code == 200 and "started." in r.text
    one = last_id()
    until(lambda: jobs.get(one)["status"] == "finished")
    runs = store.runs()
    assert len(runs) == 1 and runs[0]["metrics"]["map50"] == 0.6 and "cv_group" not in jobs.get(one)["form"]
    assert "/admin/training/retry" in c.get(f"/admin/part/cv/{ids_[0]}").text and "/admin/training/retry" in c.get("/admin/part/trainjobs").text
    assert c.post("/admin/training/retry", data={"csrf": csrf, "job": "99999"}).status_code == 400   # unknown training
    r = c.post("/admin/training/retry", data={"csrf": csrf, "job": str(ids_[0])})
    assert r.status_code == 200 and "started again" in r.text, r.text[-800:]
    new = last_id() - 2
    assert [j["status"] for j in group(new)][0] in ("running", "finished") and len(group(new)) == len(ids_) and group(new)[0]["form"]["cv_group"] != group(ids_[0])[0]["form"]["cv_group"]
    until(lambda: states(new) == ["finished"] * len(ids_))
    print("ok: cross-validation from the training page")


if __name__ == "__main__":
    main()
