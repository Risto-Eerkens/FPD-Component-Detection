"""The single test of a registered model on the test display (admin.training.final_test)"""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:   # pragma: no cover - psutil is in requirements.txt
    psutil = None

from fada_server import training_plan as plan
from fada_server.procs import stop_tree

TIMEOUT_S = 1800                # a test takes about a minute
BUSY = "A test on the test display is running; wait until it ends."

SCHEMA = """
CREATE TABLE IF NOT EXISTS tests(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, run_id INTEGER NOT NULL, sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS test_events(id INTEGER PRIMARY KEY AUTOINCREMENT, test_id INTEGER NOT NULL, ts TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, result TEXT);
CREATE TRIGGER IF NOT EXISTS tests_no_update BEFORE UPDATE ON tests BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER IF NOT EXISTS tests_no_delete BEFORE DELETE ON tests BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER IF NOT EXISTS test_events_no_update BEFORE UPDATE ON test_events BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER IF NOT EXISTS test_events_no_delete BEFORE DELETE ON test_events BEGIN SELECT RAISE(ABORT, 'append only'); END;
"""


def _ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class TestStore:
    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._c() as c:
            c.executescript(SCHEMA)

    def _c(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def create(self, user, run_id, sha):
        with self.lock, self._c() as c:
            return c.execute("INSERT INTO tests(ts, username, run_id, sha256) VALUES(?,?,?,?)", (_ts(), user, run_id, sha)).lastrowid

    def event(self, tid, status, detail="", result=None):
        with self.lock, self._c() as c:
            c.execute("INSERT INTO test_events(test_id, ts, status, detail, result) VALUES(?,?,?,?,?)",
                      (tid, _ts(), status, detail if isinstance(detail, str) else json.dumps(detail), None if result is None else json.dumps(result)))

    def tests(self):
        """Newest first, each with its latest status, detail, result and the process of the 'running' event."""
        last = "(SELECT {0} FROM test_events e WHERE e.test_id = t.id ORDER BY e.id DESC LIMIT 1)"
        with self._c() as c:
            rows = c.execute(f"SELECT t.*, {last.format('status')} AS status, {last.format('detail')} AS detail, {last.format('result')} AS result, {last.format('ts')} AS last_ts, "
                             "(SELECT detail FROM test_events e WHERE e.test_id = t.id AND e.status = 'running' ORDER BY e.id LIMIT 1) AS run_detail FROM tests t ORDER BY t.id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["result"] = json.loads(d["result"]) if d["result"] else None
            d["run"] = json.loads(d.pop("run_detail") or "{}")
            out.append(d)
        return out

    def for_sha(self, sha):
        """The test that counts for these weights (running or finished), else the latest failed one, else None."""
        mine = [t for t in self.tests() if t["sha256"] == sha]
        return next((t for t in mine if t["status"] in ("running", "finished")), mine[0] if mine else None)


class DisplayTester:
    def __init__(self, settings, runs, trainer, gpu_info, notify=None, script=None, watch=True):
        """runs: the TrainingStore; trainer: the Trainer (its pipeline, dataset, lock and GPU rule are used); notify(test, status) after a test ends."""
        self.settings, self.runs, self.trainer, self.gpu_info, self.notify = settings, runs, trainer, gpu_info, notify
        self.script = Path(script) if script else Path(__file__).resolve().parent / "display_eval.py"
        self.dir = settings.data_dir / "display_tests"
        self.store = TestStore(self.dir / "tests.db")
        self.procs = {}
        trainer.blockers.append(self.blocker)
        if watch:
            threading.Thread(target=self._loop, daemon=True, name="display-test-watch").start()

    def _loop(self):
        while True:
            try:
                self.poll()
            except Exception:   # noqa: BLE001 - the watcher must never die
                pass
            time.sleep(3)

    def blocker(self):
        """Asked by the Trainer before a training starts."""
        return BUSY if any(t["status"] == "running" for t in self.store.tests()) else ""

    def final_test(self):
        return plan.rules(self.trainer.cfg)[0]

    def photos(self):
        """(file names of the test display, '') or (None, why not)."""
        final = self.final_test()
        if not final:
            return None, "No final test display is set (admin.training.final_test in config.yaml)."
        base, _ = plan.read_base(self.settings, self.trainer.cfg)
        names = [p["name"] for p in base.get(final, [])]
        if not names:
            return None, f"There are no photos of {final} in the base dataset of this server."
        labels = self.trainer.dataset / "labels" / "train"
        missing = [n for n in names if not (labels / (Path(n).stem + ".txt")).is_file()]
        if missing:
            return None, f"{len(missing)} photos of {final} have no labels on this server."
        return names, ""

    def _seen_by_training(self, run, names):
        m = re.match(r"^server job (\d+)$", run.get("tag") or "")
        if not m:
            return False
        fold = self.trainer.pipe / "folds" / self.trainer.tag(int(m.group(1)))
        used = set()
        for f in ("train.txt", "val.txt"):
            if (fold / f).is_file():
                used |= {Path(l.strip()).name for l in (fold / f).read_text().splitlines() if l.strip()}
        return bool(used & set(names))

    def check(self, run_id):
        """(reason it cannot be tested, '' if it can; the run; the weights file; their SHA-256; the photos). Nothing is started."""
        no = lambda why: (why, None, None, None, None)
        run = self.runs.run(run_id)
        if run is None:
            return no("There is no such training.")
        if not run.get("weights"):
            return no("This training has no weights: it cannot be tested.")
        w = self.settings.data_dir / run["weights"]
        if not w.is_file():
            return no("The weights file of this training is not on this server any more.")
        sha = _sha256(w)
        old = self.store.for_sha(sha)
        if old and old["status"] == "finished":
            return no(f"These weights were already tested on {self.final_test()} (run {old['run_id']}). A model is tested only once.")
        if old and old["status"] == "running":
            return no("These weights are being tested now.")
        names, why = self.photos()
        if why:
            return no(why)
        if self._seen_by_training(run, names):
            return no(f"The training of this model used photos of {self.final_test()}: its result would not be a test.")
        return "", run, w, sha, names

    def start(self, run_id, user):
        """Starts the test of run `run_id`. Returns '' or the reason it did not start (nothing is recorded then)."""
        with self.trainer.lock:   # a training cannot start between the checks and the start of the test
            why, run, w, sha, names = self.check(run_id)
            if why:
                return why
            if any(j["status"] == "running" for j in self.trainer.jobs.jobs(50)):
                return "A training is running; the test can start when it ends."
            if self.trainer.cv_active():   # between two folds nothing runs for a few seconds
                return "A cross-validation is running; the test can start when it ends."
            gpu = self.gpu_info()
            if not gpu.get("ok"):
                return "There is no GPU on this server that can run the test."
            why = self.trainer.can_start(gpu.get("id"))
            if why:
                return why
            tid = self.store.create(user, run_id, sha)
            d = self.dir / str(tid)
            d.mkdir(parents=True, exist_ok=True)
            (d / "job.json").write_text(json.dumps({"weights": str(w), "dataset": str(self.trainer.dataset), "photos": names,
                                                    "classes": list(self.settings.classes), "hazard": list(self.settings.hazard_classes)}))
            env = {**os.environ, "PYTHONUTF8": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"} | ({"CUDA_VISIBLE_DEVICES": gpu["id"]} if str(gpu.get("id", "")).startswith("GPU-") else {})
            try:
                with open(d / "log.txt", "wb") as out:
                    proc = subprocess.Popen([sys.executable, str(self.script), "--job", str(d / "job.json"), "--out", str(d / "result.json")], cwd=d, env=env, stdout=out,
                                            stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                self.store.event(tid, "failed", f"could not start: {e}")
                return f"Could not start the test: {e}"
            self.procs[tid] = proc
            self.store.event(tid, "running", {"pid": proc.pid, "ctime": psutil.Process(proc.pid).create_time() if psutil else 0, "gpu": gpu.get("name"), "since": time.time()})
            return ""

    def _alive(self, t):
        proc = self.procs.get(t["id"])
        if proc is not None:
            return proc.poll() is None
        pid, ctime = t["run"].get("pid"), t["run"].get("ctime")   # started before a restart of the server
        if not pid or not psutil:
            return False
        try:
            p = psutil.Process(pid)
            return p.status() != psutil.STATUS_ZOMBIE and (not ctime or abs(p.create_time() - ctime) < 2)
        except psutil.Error:
            return False

    def poll(self):
        with self.trainer.lock:
            for t in self.store.tests():
                if t["status"] != "running":
                    continue
                if self._alive(t):
                    if time.time() - t["run"].get("since", time.time()) > TIMEOUT_S:
                        stop_tree(t["run"]["pid"], True, t["run"].get("ctime"))   # the process started by this test, by its number
                    continue
                self.procs.pop(t["id"], None)
                d = self.dir / str(t["id"])
                try:
                    res = json.loads((d / "result.json").read_text())
                    status, detail = "finished", f"mask mAP50 {res['mAP50_mask']:.3f}"
                except (OSError, ValueError, KeyError, TypeError):
                    try:
                        tail = (d / "log.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1][:200]
                    except (OSError, IndexError):
                        tail = "no result was written"
                    res, status, detail = None, "failed", tail
                self.store.event(t["id"], status, detail, res)
                if self.notify:
                    self.notify(t, status)
