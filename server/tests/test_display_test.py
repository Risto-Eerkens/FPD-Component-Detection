"""The one test of a model on the test display (fada_server/display_test.py, display_eval.py): no GPU, no real model, invented photos"""
import json
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_server import display_eval as de
from fada_server import display_test as dt
from fada_server import training_jobs as tj

CLASSES = ["main_board", "backlight_strip", "led_strip"]
FAKE = '''import json, sys, time
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
job = json.loads(Path(a["--job"]).read_text())
assert len(job["photos"]) == 40 and Path(job["weights"]).is_file()
flag = Path(job["dataset"]) / "fail"
slow = Path(job["dataset"]) / "slow"
while slow.exists(): time.sleep(0.05)
if flag.exists(): print("boom: fake failure"); sys.exit(1)
Path(a["--out"]).write_text(json.dumps({"mAP50_mask": 0.5, "n_images": 40, "per_class": []}))
'''


def check_metric():
    from PIL import Image
    base = Path(tempfile.mkdtemp()); (base / "images" / "train").mkdir(parents=True); (base / "labels" / "train").mkdir(parents=True)
    Image.new("RGB", (640, 480)).save(base / "images" / "train" / "1_Color.png")
    (base / "labels" / "train" / "1_Color.txt").write_text("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n1 0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9\n")
    job = {"dataset": str(base), "photos": ["1_Color.png"], "classes": CLASSES, "hazard": ["backlight_strip", "led_strip"]}
    gt = lambda path, grid: de.rasterize(de.read_polys(path), *grid)
    perfect = de.run(job, lambda p, g: (np.array([0, 1]), np.array([0.9, 0.8]), gt(p, g)))
    assert perfect["mAP50_mask"] > 0.99 and perfect["hazard_recall@0.25"] == 1.0 and perfect["hazard_fp_per_img@0.25"] == 0 and perfect["hazard_objects"] == 1 and len(perfect["per_class"]) == 2
    nothing = de.run(job, lambda p, g: (np.zeros(0, int), np.zeros(0), np.zeros((0, *g), bool)))
    assert nothing["mAP50_mask"] == 0 and nothing["hazard_recall@0.1"] == 0
    other_lamp = de.run(job, lambda p, g: (np.array([2]), np.array([0.15]), gt(p, g)[1:]))   # the other hazard class counts, only at the lower threshold
    assert other_lamp["hazard_recall@0.1"] == 1.0 and other_lamp["hazard_recall@0.25"] == 0
    (base / "labels" / "train" / "1_Color.txt").write_text("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n")
    no_lamp = de.run(job, lambda p, g: (np.zeros(0, int), np.zeros(0), np.zeros((0, *g), bool)))
    assert no_lamp["hazard_recall@0.25"] is None and json.dumps(no_lamp, allow_nan=False)
    try:
        de.run({**job, "photos": ["2_Color.png"]}, None)
        raise AssertionError("a missing photo was accepted")
    except SystemExit as e:
        assert "missing" in str(e)


def main():
    check_metric()
    base = Path(tempfile.mkdtemp()); data = base / "data"; data.mkdir()
    for d in ("images/train", "labels/train", "folds/srv7", "folds/srv8"):
        (base / d).mkdir(parents=True)
    names = [f"{n}_Color.png" for n in range(321, 361)]
    (base / "metadata.csv").write_text("image,display_id\n" + "".join(f"{n},D7\n" for n in names))
    for n in names:
        (base / "images/train" / n).write_bytes(b"x"); (base / "labels/train" / n.replace(".png", ".txt")).write_text("")
    (base / "folds/srv7/train.txt").write_text("images/train/1_Color.png\n"); (base / "folds/srv7/val.txt").write_text("images/train/2_Color.png\n")
    (base / "folds/srv8/train.txt").write_text(f"images/train/1_Color.png\nimages/train/{names[0]}\n")
    (base / "fake_eval.py").write_text(FAKE)
    for f, body in (("a.pt", b"PKa"), ("b.pt", b"PKb"), ("c.pt", b"PKc")):
        (data / f).write_bytes(body)
    table = {1: {"tag": "server job 7", "weights": "a.pt"}, 2: {"tag": "the same weights again", "weights": "a.pt"}, 3: {"tag": "server job 8", "weights": "b.pt"},
             4: {"tag": "no weights", "weights": ""}, 5: {"tag": "from a log", "weights": "c.pt"}}
    runs = SimpleNamespace(run=lambda i: table.get(i))
    jobs = tj.JobStore(data / "training.db")
    settings = SimpleNamespace(data_dir=data, classes=CLASSES, hazard_classes=["backlight_strip", "led_strip"])
    used = [100]
    tj.gpu_used_mib = lambda gpu_id=None: used[0]
    trainer = SimpleNamespace(cfg={"final_test": "D7", "pipeline_dir": str(base), "dataset_dir": str(base)}, pipe=base, dataset=base, jobs=jobs, lock=threading.RLock(), blockers=[], busy_mib=1500, store=SimpleNamespace(sam_gpu=lambda: (None, None)), tag=lambda j: f"srv{j}", cv_active=lambda: False)
    trainer.can_start = lambda g=None: tj.Trainer.can_start(trainer, g)
    gpu = {"ok": True, "id": "GPU-x", "name": "fake"}
    seen = []
    T = dt.DisplayTester(settings, runs, trainer, lambda: gpu, notify=lambda t, s: seen.append((t["run_id"], s)), script=base / "fake_eval.py", watch=False)

    def wait():
        for _ in range(200):
            T.poll()
            if not any(t["status"] == "running" for t in T.store.tests()):
                return
            time.sleep(0.05)
        raise AssertionError("the test did not end")

    assert "no such training" in T.start(99, "u") and "no weights" in T.start(4, "u") and "used photos of D7" in T.start(3, "u")
    full = trainer.cfg; trainer.cfg = {**full, "final_test": ""}; assert "No final test display" in T.start(1, "u"); trainer.cfg = {**full, "final_test": "D9"}; assert "no photos of D9" in T.start(1, "u"); trainer.cfg = full
    lab = base / "labels/train/321_Color.txt"; lab.unlink(); assert "have no labels" in T.start(1, "u"); lab.write_text("")
    used[0] = 9000; assert "GPU is in use" in T.start(1, "u"); used[0] = 100
    gpu["ok"] = False; assert "no GPU" in T.start(1, "u"); gpu["ok"] = True
    trainer.cv_active = lambda: True; assert "cross-validation is running" in T.start(1, "u"); trainer.cv_active = lambda: False   # also between two folds
    jid = jobs.create("u", "s", {}, {}, None); jobs.event(jid, "running", {}); assert "training is running" in T.start(1, "u"); jobs.event(jid, "finished", "")
    assert T.store.tests() == []   # nothing recorded by the refused starts
    # a failed test can be tried again
    (base / "fail").write_text(""); assert T.start(1, "u") == ""; wait()
    t = T.store.tests()[0]; assert t["status"] == "failed" and "boom" in t["detail"] and t["result"] is None
    (base / "fail").unlink(); (base / "slow").write_text("")
    assert T.start(1, "u") == ""
    assert T.blocker() == dt.BUSY and trainer.can_start("GPU-x") == dt.BUSY and "being tested" in T.start(2, "u") and T.start(5, "u") == dt.BUSY   # one at a time, no training meanwhile
    (base / "slow").unlink(); wait()
    t = T.store.tests()[0]; assert t["status"] == "finished" and t["result"]["mAP50_mask"] == 0.5 and trainer.can_start("GPU-x") == "" and seen == [(1, "failed"), (1, "finished")]
    assert "already tested" in T.start(1, "u") and "already tested" in T.start(2, "u")   # once per weights file, also under another name
    assert T.start(5, "u") == ""; wait()   # a run read from a log with other weights can be tested
    for sql in ("DELETE FROM tests", "UPDATE test_events SET status = 'failed'", "DELETE FROM test_events"):
        try:
            with sqlite3.connect(T.store.path) as c:
                c.execute(sql)
            raise AssertionError("the records are not append-only: " + sql)
        except sqlite3.IntegrityError:
            pass
    # a server restarted while a test ran: the result file decides
    (base / "slow").write_text(""); table[6] = {"tag": "x", "weights": "d.pt"}; (data / "d.pt").write_bytes(b"PKd")
    assert T.start(6, "u") == ""
    proc = T.procs.pop(T.store.tests()[0]["id"])
    T.poll(); assert T.store.tests()[0]["status"] == "running"
    (base / "slow").unlink(); proc.wait(timeout=10); T.poll(); assert T.store.tests()[0]["status"] == "finished"
    print("ok: display test")


if __name__ == "__main__":
    main()
