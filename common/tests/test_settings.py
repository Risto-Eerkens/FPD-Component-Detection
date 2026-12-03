"""Run: python common/tests/test_settings.py   (or pytest, if installed)"""
import sys, tempfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fada_common.settings import load_classes, load_settings


def test_real_config():
    s = load_settings()
    assert s.thresholds.detect_conf_default == 0.5 and s.limits.request_timeout_s == 10 and s.thresholds.review_below == 0.6 and s.thresholds.hazard_conf == 0.10 and s.thresholds.slider_default == 0.25
    assert len(s.classes) == 21 and set(s.hazard_classes) <= set(s.classes)


def _bad(text):
    p = Path(tempfile.mkdtemp()) / "classes.yaml"; p.write_text(text)
    try:
        load_classes(p)
    except ValueError:
        return True
    return False


def test_classes_rules():
    assert _bad("version: 1\nclasses:\n  - {id: 0, name: a}\n  - {id: 2, name: b}\n")   # gap in ids
    assert _bad("version: 1\nclasses:\n  - {id: 0, name: a}\n  - {id: 1, name: a}\n")   # duplicate name


if __name__ == "__main__":
    test_real_config(); test_classes_rules(); print("ok")
