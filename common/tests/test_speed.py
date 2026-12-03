"""Run from the repository root: python common/tests/test_speed.py"""
import sys
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from PIL import Image

from need import need
from fada_common.settings import load_settings
from fada_common.core.detector import Detector


def main():
    need("folds/D1/val.txt")
    s = load_settings()
    det = Detector(s)
    assert "x" in det.models and "s" in det.models
    det.hw = dict(det.hw, cores=4, ram_gb=3)   # weak hardware: auto still decides by time only
    det.est_s["x"] = s.limits.auto_max_seconds * 0.5
    img = Image.open(Path("folds/D1/val.txt").read_text().splitlines()[0]).convert("RGB")
    lim = s.limits.speed_max_seconds
    now = time.monotonic()

    assert det.recent_s("x") is None and det.pick("auto") == "x"
    det.recent["x"].append((now, lim * 0.5)); assert det.recent_s("x") is None   # one sample is not enough
    # two real times of 6 s
    det.recent["x"].clear(); det.recent["x"].extend([(now, 6.0), (now, 6.0)])
    assert abs(det.recent_s("x") - 6.0 * s.limits.speed_safety) < 1e-9 and det.pick("auto") == "s" and det.pick("x") == "x"
    r = det.detect(img, "auto"); assert r["model"]["size"] == "s" and "auto_model_downgraded" in r["warnings"], r["warnings"]
    r = det.detect(img, "x"); assert r["model"]["size"] == "x" and "auto_model_downgraded" not in r["warnings"]
    h = det.health()["models"]; assert h["x"]["recent_s_per_photo"] is not None and h["x"]["estimated_s_per_photo"] is not None
    # fast real times: auto goes back to x (the 6 s samples fall out of the window of 5)
    det.recent["x"].clear(); det.recent["x"].extend([(now, 0.5)] * 3)
    assert det.pick("auto") == "x"
    # old samples do not count: a downgraded x is retried after speed_window_s
    det.recent["x"].clear(); det.recent["x"].extend([(now - s.limits.speed_window_s - 10, 9.0)] * 3)
    assert det.recent_s("x") is None and det.pick("auto") == "x"
    # one slow request carries the warning slow_inference
    det.cfg = replace(det.cfg, limits=replace(det.cfg.limits, speed_max_seconds=0.001))
    r = det.detect(img, "s"); assert "slow_inference" in r["warnings"], r["warnings"]
    # a model blocked at start-up is timed again
    x = det.models.pop("x"); det.blocked["x"] = x; det.unavailable["x"] = "estimated 9.0 s per photo, above the limit"
    det.cfg = replace(det.cfg, limits=replace(det.cfg.limits, speed_max_seconds=lim))
    assert det.pick("x" if False else "auto") == "s" and "x" not in det.models
    import fada_common.core.detector as cd
    clock = {"t": 0.0, "dt": 9.0}
    class FakeTime:
        def perf_counter(self_): clock["t"] += clock["dt"] / 2; return clock["t"]
        def __getattr__(self_, n): return getattr(time, n)
    cd.time = FakeTime()
    try:
        assert det.retime("x") is False and "x" in det.blocked and det.est_s["x"] > lim and "measured again" in det.unavailable["x"]
        clock["dt"] = 0.5
        assert det.retime("x") is True and "x" in det.models and "x" not in det.blocked and "x" not in det.unavailable and det.est_s["x"] <= lim
    finally:
        cd.time = time
    assert det.retime("x") is False   # nothing blocked any more
    # the background loop of the API calls retime when the API is idle (and not otherwise)
    import tempfile
    from fastapi.testclient import TestClient
    from fada_common.main import create_app
    from fada_common.core.camera import CameraSource
    from fada_common.core.hands import NoHands
    calls = []
    det.blocked["x"] = det.models.pop("x"); det.retime = lambda size, runs=2: calls.append(size) or False
    fast = replace(s, limits=replace(s.limits, retime_s=0.2, retime_idle_s=0.0), stations_file=Path(tempfile.mkdtemp()) / "st.yaml", data_dir=Path(tempfile.mkdtemp()))
    with TestClient(create_app(fast, det, camera=CameraSource(), hands=NoHands())):
        time.sleep(1.0)
    assert calls and set(calls) == {"x"}, calls
    calls.clear(); det.last_used = time.monotonic()
    busy = replace(fast, limits=replace(fast.limits, retime_idle_s=3600.0))   # a recent request: the timing waits
    with TestClient(create_app(busy, det, camera=CameraSource(), hands=NoHands())):
        time.sleep(0.8)
    assert not calls, calls
    # the window keeps only the last speed_window samples
    assert det.recent["s"].maxlen == s.limits.speed_window
    print("ok: speed")


if __name__ == "__main__":
    main()
