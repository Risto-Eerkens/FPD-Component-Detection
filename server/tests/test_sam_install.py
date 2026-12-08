"""The SAM installation: the function copy for each model and hardware, the commands, the checks before it starts"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_server import sam_install as si
from sam_fakes import make_fake_cvat


def main():
    if os.name == "nt":
        print("skipped: SAM installation (nuctl) is not supported on Windows"); return
    root = Path(tempfile.mkdtemp())
    fk = make_fake_cvat(root)
    out = root / "out"
    uuid = "GPU-0a1b2c3d-1111-2222-3333-444455556666"
    for model, mtype, wfile in (("b", "vit_b", "sam_vit_b_01ec64.pth"), ("l", "vit_l", "sam_vit_l_0b3195.pth"), ("h", "vit_h", "sam_vit_h_4b8939.pth")):
        y = si.build_function(fk["dir"], out / model, model)
        t = y.read_text(); h = (y.parent / "model_handler.py").read_text()
        assert y.name == "function.yaml" and f"sam-{mtype.replace('_', '-')}" in t and f"sam.{mtype}" in t and wfile in t and f"ViT-{model.upper()}" in t and "NVIDIA_VISIBLE_DEVICES" not in t
        assert wfile in h and f'"{mtype}"' in h and "vit_h_4b8939" not in (h if model != "h" else "")
    y = si.build_function(fk["dir"], out / "g", "l", uuid); t = y.read_text()
    assert y.name == "function-gpu.yaml" and f"NVIDIA_VISIBLE_DEVICES={uuid}" in t and "=all" not in t and "vit_l:latest-gpu" in t
    for bad in ("GPU-x; rm -rf /", "GPU-", "0", "GPU-12345678 && id"):
        try: si.build_function(fk["dir"], out / "bad", "b", bad); assert False, bad
        except si.InstallError: pass
    try: si.build_function(fk["dir"], out / "bad", "z"); assert False
    except si.InstallError: pass
    steps = si.commands(fk["nuctl"], y)
    assert steps[0]["tolerant"] and steps[0]["argv"][1:3] == ["create", "project"] and not steps[1]["tolerant"] and "deploy" in steps[1]["argv"] and all(isinstance(w, str) for s in steps for w in s["argv"])   # words, no shell
    # the original CVAT files are not touched
    assert "sam-vit-h" in (Path(fk["dir"]) / si.SRC_REL / "function.yaml").read_text()
    # checks before it starts
    _home = os.environ.get("HOME"); os.environ["HOME"] = tempfile.mkdtemp()   # find_nuctl also looks in the home folder: keep a real nuctl there out of the test
    for cfg, word in (({}, "CVAT was not found in"), ({"nuctl": str(root / "nope"), "dir": fk["dir"]}, "nuctl program was not found"), ({"nuctl": fk["nuctl"], "dir": str(root / "nodir")}, "was not found")):
        try: si.paths(cfg); assert False
        except si.InstallError as e: assert word in str(e), str(e)
    shutil.copytree(fk["dir"], Path(os.environ["HOME"]) / "cvat")   # CVAT in the default folder: no setting needed
    assert si.paths({"nuctl": fk["nuctl"]})[1] == Path(os.environ["HOME"]) / "cvat"
    os.environ["HOME"] = _home
    assert si.paths({"nuctl": fk["nuctl"], "dir": fk["dir"]})[0] == Path(fk["nuctl"])
    # a CVAT whose function looks different: a clear error, not a half-edited copy
    (Path(fk["dir"]) / si.SRC_REL / "function.yaml").write_text("metadata:\n  name: other\n")
    try: si.build_function(fk["dir"], out / "x", "b"); assert False
    except si.InstallError as e: assert "looks different" in str(e)
    fk2 = make_fake_cvat(Path(tempfile.mkdtemp()))
    ins = si.Installer(Path(tempfile.mkdtemp()), {"nuctl": fk2["nuctl"], "dir": fk2["dir"]})
    assert ins.status()["state"] == "none"
    ins.start("b"); assert ins.status()["state"] == "running"
    try: ins.start("b"); assert False
    except si.InstallError as e: assert "already running" in str(e)
    import time
    for _ in range(100):
        if ins.status()["state"] != "running": break
        time.sleep(0.1)
    assert ins.status()["state"] == "done" and fk2["calls"].read_text().count("\n") == 2 and "deploy --project-name cvat" in fk2["calls"].read_text()
    import json
    f = ins.dir / "status.json"; st = json.loads(f.read_text()); f.write_text(json.dumps({**st, "state": "running", "pid": 999999, "ctime": 1.0}))
    assert ins.status()["state"] == "failed" and "stopped before it finished" in ins.status()["error"]
    print("ok: SAM installation")


if __name__ == "__main__":
    main()
