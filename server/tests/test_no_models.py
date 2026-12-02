"""Run from the repository root: python server/tests/test_no_models.py   (the central server starts without model weights; a station does not)"""
import dataclasses
import io
import sys
import tempfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "server")]
from fastapi.testclient import TestClient
from PIL import Image

from fada_common.auth import add_station
from fada_common.settings import load_settings
from fada_server.central import create_app


def main():
    d = Path(tempfile.mkdtemp())
    s = dataclasses.replace(load_settings(_R / "server" / "config.yaml"), stations_file=d / "stations.yaml", data_dir=d / "data", device="cpu")
    H = {"Authorization": "Bearer " + add_station(d / "stations.yaml", "t1")}
    c = TestClient(create_app(s))   # no weights anywhere: the server still starts
    assert c.get("/admin/login").status_code == 200 and c.get("/v1/health", headers=H).status_code == 200
    img = io.BytesIO(); Image.new("RGB", (64, 64)).save(img, "PNG")
    for m in ("auto", "s", "x"):
        r = c.post("/v1/detect", headers=H, data={"model": m}, files={"image": ("a.png", img.getvalue(), "image/png")})
        assert r.status_code == 409 and r.json()["error"] == "MODEL_UNAVAILABLE", (m, r.status_code, r.text)
    st = dataclasses.replace(s, admin={})   # a station (no admin site) needs a model
    try:
        create_app(st); raise SystemExit("a station started without a model")
    except RuntimeError as e:
        assert "no model usable" in str(e)
    print("ok: central server without models")


if __name__ == "__main__":
    main()
