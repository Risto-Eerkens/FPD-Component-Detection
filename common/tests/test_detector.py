"""Run from the repository root: python common/tests/test_detector.py Uses ONE validation photo of fold D1 (never D3)"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from PIL import Image

from need import need
from fada_common.settings import load_settings
from fada_common.core.detector import Detector, ModelUnavailable


def main():
    need("folds/D1/val.txt")
    s = load_settings()
    img_path = Path("folds/D1/val.txt").read_text().splitlines()[0]
    assert "D3" not in img_path
    d = Detector(s)
    print("health:", d.health())
    assert d.health()["hardware"]["inference"] in ("cpu", "gpu")   # where the models run (the operator window shows it)
    img = Image.open(img_path).convert("RGB")
    out = d.detect(img, model="s")
    assert set(out) == {"model", "timing_ms", "hazard", "warnings", "objects"} and out["model"]["size"] == "s"
    assert set(out["hazard"]) == {"present", "classes", "count", "message"}
    assert out["objects"], "no detections on a photo that has parts"
    for o in out["objects"]:
        assert o["class"] in s.classes and len(o["polygon"]) >= 3 and 0 < o["confidence"] <= 1
        assert o["review"] == (o["confidence"] < s.thresholds.review_below)
        if o["class"] not in s.hazard_classes:
            assert o["confidence"] >= s.thresholds.detect_conf_default
    low = d.detect(img, model="s", conf=0.9)
    assert len(low["objects"]) <= len(out["objects"])
    try:
        d.detect(img, conf=0)
        raise SystemExit("conf=0 should fail")
    except ValueError:
        pass
    if "x" not in d.models:
        try:
            d.detect(img, model="x"); raise SystemExit("x should be unavailable")
        except ModelUnavailable:
            pass
    print(f"ok: {len(out['objects'])} objects, {out['timing_ms']['inference']} ms, auto -> {d.pick('auto')}")


if __name__ == "__main__":
    main()
