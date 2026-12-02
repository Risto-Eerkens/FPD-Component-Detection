"""Run from the repository root: python common/tests/test_camera_kit.py"""
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fastapi.testclient import TestClient

from fada_common.auth import add_station
from fada_common.main import create_app
from fada_common.settings import load_settings
from fada_common.core.camera import CameraError, load_custom, make_camera, validate_frame
from fada_common.core.detector import Detector
from fada_common.core.hands import NoHands

CHECK = [sys.executable, "common/tools/check_camera.py"]


def bad_adapter(folder, name, body):
    """A subclass of the synthetic camera whose capture() is spoiled by `body` (code that edits the Frame f)."""
    p = Path(folder) / f"{name}.py"
    p.write_text(textwrap.dedent('''
        import numpy as np
        from PIL import Image
        from cameras_example import SyntheticCamera
        class Bad(SyntheticCamera):
            def capture(self):
                f = super().capture()
    ''') .replace("from cameras_example", "from example_synthetic") .replace("from example_synthetic", "import importlib.util as _u, pathlib as _p\n_spec = _u.spec_from_file_location('ex', _p.Path(r'%s'))\n_m = _u.module_from_spec(_spec); _spec.loader.exec_module(_m)\nSyntheticCamera = _m.SyntheticCamera\n#" % (Path("common/fada_common/cameras/example_synthetic.py").resolve())) + textwrap.indent(textwrap.dedent(body), "        ") + "\n        return f\n")
    return p


def run_check(path):
    r = subprocess.run(CHECK + ["--module", str(path), "--class", "Bad", "--frames", "3", "--out", tempfile.mkdtemp()], capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    tmp = Path(tempfile.mkdtemp())
    # the shipped example passes
    r = subprocess.run(CHECK + ["--module", "example_synthetic", "--class", "SyntheticCamera", "--out", str(tmp / "o")], capture_output=True, text=True)
    assert r.returncode == 0 and "0 failure(s)" in r.stdout and (tmp / "o" / "colour.png").exists() and (tmp / "o" / "depth.png").exists(), r.stdout
    assert "| synthetic | expected" in r.stdout and "tested on the hardware" in subprocess.run(CHECK + ["--module", "example_synthetic", "--class", "SyntheticCamera", "--model", "Fake cam", "--out", str(tmp / "o")], capture_output=True, text=True).stdout

    # faulty adapters are caught by the checker (and refused by the API, below)
    cases = {
        "metres": ("f.depth_mm = (f.depth_mm / 1000.0).astype(np.float32)", "depth must be a numpy uint16"),
        "size": ("f.depth_mm = f.depth_mm[::2, ::2].copy()", "align the depth"),
        "bgr_like_k": ("f.K = (0.0, 615.0, 320.0, 240.0)", "K must be"),
        "gray": ('f.color = f.color.convert("L")', "colour must be RGB"),
        "no_frame_type": ("f = 42", "must return Frame"),
    }
    for name, (body, msg) in cases.items():
        code, out = run_check(bad_adapter(tmp, name, body))
        assert code == 1 and msg in out, (name, code, out)
    # in millimetres but 1000 times too small: median outside 0.1 to 5 m
    code, out = run_check(bad_adapter(tmp, "tiny", "f.depth_mm = np.maximum(f.depth_mm // 1000, 1).astype(np.uint16)"))
    assert code == 1 and "METRES" in out, out
    # depth not aligned: shifted by 12 px
    code, out = run_check(bad_adapter(tmp, "shifted", "f.depth_mm = np.roll(f.depth_mm, 12, axis=1)"))
    assert code == 1 and "NOT aligned" in out, out

    # loading: unknown file / class / missing method
    for cfg in ({"type": "custom"}, {"type": "custom", "module": "nope", "class": "X"}, {"type": "custom", "module": "example_synthetic", "class": "Nope"}):
        try:
            make_camera(cfg); raise SystemExit(f"accepted {cfg}")
        except ValueError:
            pass
    nomethod = tmp / "nomethod.py"; nomethod.write_text("class C:\n    def status(self): return True, 'x'\n")
    try:
        load_custom({"module": str(nomethod), "class": "C"}); raise SystemExit("adapter without capture accepted")
    except ValueError as e:
        assert "capture" in str(e)
    cam = make_camera({"type": "custom", "module": "example_synthetic", "class": "SyntheticCamera", "options": {"width": 320, "height": 240, "fx": 300}})
    f = validate_frame(cam.capture()); assert f.color.size == (320, 240) and f.depth_mm.shape == (240, 320) and f.K[0] == 300.0
    assert cam.preview().size == (320, 240)   # preview() is added when the adapter has none

    # through the API: the synthetic camera gives camera_3d
    s = load_settings()
    stations = tmp / "stations.yaml"
    s = replace(s, stations_file=stations, data_dir=tmp / "data")
    H = {"Authorization": "Bearer " + add_station(stations, "posto-kit")}
    try:
        det = Detector(s)
    except RuntimeError as e:   # the weights are not in the repository
        print(f"ok: camera kit (the part through the API was SKIPPED: {e})")
        return
    c = TestClient(create_app(s, det, camera=make_camera({"type": "custom", "module": "example_synthetic", "class": "SyntheticCamera"}), hands=NoHands()))
    h = c.get("/v1/health", headers=H).json()["camera"]; assert h["present"] and h["type"] == "synthetic", h
    r = c.post("/v1/detect", headers=H, data={"source": "camera", "model": "s"}); assert r.status_code == 200 and r.json()["mode"] == "camera_3d", r.text
    from importlib import util
    sp = util.spec_from_file_location("bad_m", bad_adapter(tmp, "api_bad", "f.depth_mm = f.depth_mm[::2, ::2].copy()")); m = util.module_from_spec(sp); sp.loader.exec_module(m)
    cb = TestClient(create_app(s, det, camera=m.Bad(), hands=NoHands()))
    r = cb.post("/v1/detect", headers=H, data={"source": "camera", "model": "s"}); assert r.status_code == 503 and "align the depth" in r.json()["message"], r.text
    print("ok: camera kit")


if __name__ == "__main__":
    main()
