"""Station side of the model distribution against a real local server over HTTP"""
import hashlib
import json
import socket
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
sys.path.insert(0, str(_R / "server" / "tests"))
import uvicorn

from fada_common import model_update
from fada_common.dataset import DatasetStore
from fada_common.modelsync import ModelSync
from fada_common.settings import ModelCfg
from fada_common.station_link import StationLink
from fada_common.trace import TraceStore
from test_admin import make
from test_dashboard import PNG, resp
from test_modelsync import put_model


class Fake:
    """Stands for the station's detector."""
    def __init__(self, cfg, running="x"):
        self.cfg, self.running, self.swaps, self.broken = cfg, running, [], False

    def pick(self, requested="auto"):
        return self.running

    def load_candidate(self, path):
        if self.broken:
            raise ValueError("the class names of the new model differ")
        return Path(path).read_bytes(), 0.5

    def replace(self, size, mc, model, est):
        self.cfg.models[size] = mc
        self.swaps.append((size, mc.version))


def main():
    model_update.IDLE_S = 2
    model_update.APPROVE_S, model_update.UNSEEN_S = 30, 30
    s, c, tok, d = make()
    port = socket.socket(); port.bind(("127.0.0.1", 0)); n = port.getsockname()[1]; port.close()
    server = uvicorn.Server(uvicorn.Config(c.app, host="127.0.0.1", port=n, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{n}"
    for v, size in (("s1", "s"), ("s2", "s"), ("x1", "x"), ("x2", "x")):
        put_model(d, v, (v * 40000).encode(), name=f"yolo26{size}-seg", size=size)
    sync = ModelSync(d, s.stations_file)

    # the station: its own data folder, two "installed" models
    st = Path(tempfile.mkdtemp()); inst = st / "installed"; inst.mkdir()
    for z in "sx":
        (inst / f"{z}.pt").write_bytes(f"installed-{z}".encode())
    base = {z: ModelCfg(f"yolo26{z}-seg", f"{z}0", inst / f"{z}.pt") for z in "sx"}
    cfg = replace(s, data_dir=st / "data", stations_file=s.stations_file, models=dict(base), admin={}, central={"url": url})
    trace = TraceStore(cfg.data_dir, 14); data = DatasetStore(cfg.data_dir / "dataset_log", cfg.classes, cfg.classes_version)
    det = Fake(cfg)

    def station():
        up = model_update.ModelUpdater(cfg, det, threading.Lock(), data)
        link = StationLink(cfg, data, cfg.models, up); link.token, link.station = tok, "posto-t"
        return up, link
    up, link = station()

    def run(rounds=4, yes=True):
        for _ in range(rounds):
            assert link.heartbeat(url, tok) == "connected"
            if up.ask and yes:
                up.answer(True)
            if up.thread:
                up.thread.join(10)
        up.flush_reports(url, tok)
    detect = lambda rid, ts=None: trace.record_request(resp(rid, ts or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "posto-t"), PNG)
    status = lambda: {r["version"]: r["status"] for r in [sync.get(i) for i in range(1, 40)] if r}

    # no 'End display' yet: never ready, nothing is handed over
    sync.create("posto-t", "install", "s1", "ana"); sync.create("posto-t", "install", "x1", "ana")
    detect("r1"); assert up.seconds_to_ready("posto-t") is None
    run(1); assert status() == {"s1": "pending", "x1": "pending"} and sync.state("posto-t")["ready"] == 0
    assert set(sync.models_of("posto-t")) == {"s", "x"}
    # End display: ready only after the idle time
    time.sleep(1.1); trace.record_display("posto-t"); assert 0 < up.seconds_to_ready("posto-t") <= 2 and not up.ready("posto-t")
    time.sleep(1.1); detect("r2"); assert up.seconds_to_ready("posto-t") is None
    time.sleep(1.1); trace.record_display("posto-t"); time.sleep(2.1); assert up.ready("posto-t")
    # the size in use (x) goes first, then s
    link.heartbeat(url, tok)
    q = up.status()["question"]; assert q and q["action"] == "install" and [o["size"] for o in q["orders"]] == ["x", "s"] and q["seconds_left"] >= 29 and not det.swaps, q
    assert sync.get(2)["status"] == "sent"
    up.answer(True); up.thread.join(10); assert det.swaps == [("x", "x1")], det.swaps
    mid = up.status(); assert mid["active"] and mid["progress"]["phase"] == "next" and mid["progress"]["total"] == 2 and mid["notice"] is None, mid
    run(2); assert det.swaps == [("x", "x1"), ("s", "s1")] and status() == {"s1": "active", "x1": "active"}, (det.swaps, status())
    u = up.status(); assert not u["active"] and u["notice"]["action"] == "install" and [(r["size"], r["version"], r["ok"]) for r in u["notice"]["results"]] == [("x", "x1", True), ("s", "s1", True)], u
    assert sync.models_of("posto-t")["x"]["version"] == "x1" and sync.models_of("posto-t")["s"]["version"] == "s1"
    up.seen("wrong"); assert up.status()["notice"]; up.seen(u["notice"]["id"]); assert up.status()["notice"] is None
    # remembered after a restart
    again = model_update.apply_saved_models(replace(cfg, models=dict(base)))
    assert again.models["x"].version == "x1" and again.models["s"].version == "s1" and again.models["x"].weights.parent == (cfg.data_dir / "models").resolve()
    assert inst.joinpath("x.pt").exists()
    # a station that uses s (i3): s goes first
    det.running = "s"; det.swaps.clear()
    sync.create("posto-t", "install", "x2", "ana"); sync.create("posto-t", "install", "s2", "ana"); run(3)
    assert det.swaps == [("s", "s2"), ("x", "x2")], det.swaps
    assert sorted(p.name for p in (cfg.data_dir / "models").iterdir()) == ["s-s2.pt", "x-x2.pt"]   # one received file per size
    up.seen(up.status()["notice"]["id"])
    # roll back
    det.swaps.clear(); sync.create("posto-t", "rollback", "s1", "ana"); sync.create("posto-t", "rollback", "x1", "ana"); run(3)
    n_ = up.status()["notice"]; assert n_["action"] == "rollback" and det.swaps == [("s", "s1"), ("x", "x1")] and all(r["ok"] for r in n_["results"]), (n_, det.swaps)
    up.seen(n_["id"])
    # the new model cannot be used
    det.broken = True; det.swaps.clear(); i = sync.create("posto-t", "install", "x2", "ana"); run(2)
    assert not det.swaps and cfg.models["x"].version == "x1" and sync.get(i)["status"] == "failed" and "class names" in sync.get(i)["detail"]
    r_ = up.status()["notice"]["results"][0]; assert not r_["ok"] and "class names" in r_["detail"]
    assert sorted(p.name for p in (cfg.data_dir / "models").iterdir()) == ["s-s1.pt", "x-x1.pt"]
    det.broken = False
    # an order with a wrong signature is not even downloaded
    i = sync.create("posto-t", "install", "x2", "ana")
    real = ModelSync.sign; ModelSync.sign = lambda *a: "0" * 64
    try:
        run(2)
    finally:
        ModelSync.sign = real
    assert sync.get(i)["status"] == "failed" and "signature" in sync.get(i)["detail"] and not det.swaps
    # the station is restarted in the middle of an order: the server is told it failed
    i = sync.create("posto-t", "install", "x2", "ana")
    sync.deliver("posto-t", True, {"size": "x"}, 1e6); sync.result(i, "downloading", None)
    f = cfg.data_dir / "models.json"; j = json.loads(f.read_text()); j["doing"] = {"id": i, "action": "install", "size": "x", "version": "x2"}; f.write_text(json.dumps(j))
    up, link = station(); up.flush_reports(url, tok)
    assert sync.get(i)["status"] == "failed" and "restarted" in sync.get(i)["detail"] and not up.status()["active"] and up.status()["notice"]
    # saved photos whose display is not finished: not ready
    import io
    from PIL import Image
    photo = io.BytesIO(); Image.new("RGB", (64, 48)).save(photo, "PNG")
    data.add("posto-t", photo.getvalue(), "[]", "r2", None); assert up.seconds_to_ready("posto-t") is None
    data.close_group("posto-t"); trace.record_display("posto-t"); time.sleep(2.1); assert up.ready("posto-t")
    # --- the question: a station that has done nothing yet is free at once
    fresh = TraceStore(st / "fresh", 14)
    u2 = model_update.ModelUpdater(replace(cfg, data_dir=st / "fresh"), det, threading.Lock(), DatasetStore(st / "fresh" / "dataset_log", cfg.classes, cfg.classes_version))
    assert u2.seconds_to_ready("posto-t") == 0
    # a station that opens again is free: photos and requests of before the start do not count, the first new photo makes it busy
    data.add("posto-t", photo.getvalue(), "[]", "r3", None); detect("r3"); time.sleep(1.1)
    u3 = model_update.ModelUpdater(cfg, det, threading.Lock(), data)
    assert up.seconds_to_ready("posto-t") is None and u3.seconds_to_ready("posto-t") is not None
    detect("r4"); assert u3.seconds_to_ready("posto-t") is None
    data.close_group("posto-t"); trace.record_display("posto-t"); time.sleep(2.1); assert up.ready("posto-t")
    up.seen(up.status()["notice"]["id"]) if up.status()["notice"] else None
    # No: postponed, not asked again until another FPD is finished and the station is free
    det.swaps.clear(); i = sync.create("posto-t", "install", "x2", "ana"); run(1, yes=False); assert up.status()["question"]
    up.answer(False); time.sleep(0.5)
    assert not up.status()["question"] and sync.get(i)["status"] == "pending" and sync.get(i)["refusals"] == 1 and up.postponed("posto-t") == [i]
    run(2, yes=False); assert not up.status()["question"] and sync.get(i)["status"] == "pending" and not det.swaps
    time.sleep(1.1); trace.record_display("posto-t"); assert up.postponed("posto-t") == [i]   # finished, but not free for IDLE_S yet
    time.sleep(2.1); assert up.postponed("posto-t") == []
    run(1, yes=False); assert up.status()["question"] and sync.get(i)["status"] == "sent"
    # the count-down answers Yes by itself
    model_update.APPROVE_S = 1
    assert up.status(hold=True)["question"] is None
    for _ in range(8):
        time.sleep(0.25); up.status(hold=True)
    assert up.ask and not det.swaps
    assert up.status()["question"]; time.sleep(1.6); up.thread.join(10); assert det.swaps == [("x", "x2")] and sync.get(i)["status"] == "active", det.swaps
    up.seen(up.status()["notice"]["id"])
    # no window at all: Yes after UNSEEN_S
    model_update.UNSEEN_S = 1; det.swaps.clear(); i = sync.create("posto-t", "install", "x1", "ana"); link.heartbeat(url, tok); time.sleep(1.6); up.thread.join(10)
    assert det.swaps == [("x", "x1")] and sync.get(i)["status"] == "active"; up.seen(up.status()["notice"]["id"])
    model_update.APPROVE_S, model_update.UNSEEN_S = 30, 30
    # a roll back is asked in the middle of an FPD; a new model is not
    detect("r9", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 1))); assert up.seconds_to_ready("posto-t") is None
    i = sync.create("posto-t", "install", "s2", "ana"); run(1, yes=False); assert up.status()["question"] is None and sync.get(i)["status"] == "pending"; sync.cancel(i)
    i = sync.create("posto-t", "rollback", "x2", "ana"); run(1, yes=False); q = up.status()["question"]; assert q and q["action"] == "rollback", q
    up.answer(False); time.sleep(0.5); run(1, yes=False); assert up.status()["question"] is None and sync.get(i)["status"] == "pending"
    for n in range(2, 6):
        time.sleep(1.1); trace.record_display("posto-t"); time.sleep(2.1); run(1, yes=False); assert up.status()["question"], n
        up.answer(False); time.sleep(0.5)
    assert sync.get(i)["status"] == "refused" and sync.get(i)["refusals"] == 5
    assert "posto-t" in c.app.state.notifications.items("ana")[0]["name"]
    # cancelled on the site while the question is on the screen: the question goes away
    i = sync.create("posto-t", "rollback", "x2", "ana"); run(1, yes=False); assert up.status()["question"]
    sync.cancel(i); run(1, yes=False); assert up.status()["question"] is None and not up.status()["active"]
    # cancelled while the question is on the screen and the count-down ends before the station hears of it
    model_update.APPROVE_S = 1; det.swaps.clear()
    i = sync.create("posto-t", "rollback", "x2", "ana"); run(1, yes=False); assert up.status()["question"]
    sync.cancel(i); time.sleep(1.6); up.thread.join(10)
    u = up.status(); assert not det.swaps and u["notice"] is None and not u["active"] and not u["question"] and sync.get(i)["status"] == "cancelled", u
    # the link asks often while a question is on the screen
    model_update.APPROVE_S = 30; link.start(); i = sync.create("posto-t", "rollback", "x2", "ana"); link.wake.set()
    for _ in range(40):
        time.sleep(0.25)
        if up.ask:
            break
    assert up.ask; sync.cancel(i); t0 = time.time()
    while up.ask and time.time() - t0 < 8:
        time.sleep(0.25)
    assert not up.ask and time.time() - t0 < 6; link.stopped = True; link.wake.set()
    # right after 'End FPD' not even a roll back is asked: the window comes after IDLE_S
    link.stopped = False; time.sleep(1.1); trace.record_display("posto-t"); t0 = time.time()
    i = sync.create("posto-t", "rollback", "x2", "ana"); run(1, yes=False); assert up.status()["question"] is None and not up.ask
    time.sleep(max(0, 2.1 - (time.time() - t0))); run(1, yes=False); assert up.status()["question"]["action"] == "rollback"
    sync.cancel(i); run(1, yes=False)
    server.should_exit = True
    print("ok: model update on the station")


if __name__ == "__main__":
    main()
