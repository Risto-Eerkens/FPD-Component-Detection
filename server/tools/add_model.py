"""Put a trained model into the model store of the server (the stations get it through the Stations page)"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_common.modelsync import MODEL_FILE, VERSION_RE, ModelStore, sha256_file
from fada_common.settings import load_settings

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("file"); ap.add_argument("--name", required=True, help="model name, e.g. yolo26s-seg"); ap.add_argument("--version", required=True)
ap.add_argument("--size", choices=["s", "x"], required=True, help="model size: which model of the station it replaces"); ap.add_argument("--map50", type=float, help="validation mask mAP50 (informative)")
a = ap.parse_args()
src = Path(a.file)
if not src.is_file() or src.suffix != ".pt":
    sys.exit("the file must be an existing .pt file")
if not VERSION_RE.match(a.version):
    sys.exit("the version may only have letters, digits, '.', '_' and '-' (max 60 characters, starting with a letter or digit)")
root = load_settings().data_dir / "model_store"
if ModelStore(root).get(a.version, a.size):
    sys.exit(f"version {a.version} ({a.size}) is already in the store; versions are never overwritten: use a new version")
dst = root / a.version if not (root / a.version).exists() else root / f"{a.version}--{a.size}"   # the other size may have the same version name
if dst.exists():
    sys.exit(f"the folder {dst} already exists; versions are never overwritten: use a new version")
dst.mkdir(parents=True)
shutil.copy2(src, dst / MODEL_FILE)
(dst / "model.yaml").write_text(yaml.safe_dump({"name": a.name, "version": a.version, "size": a.size, "map50": a.map50, "sha256": sha256_file(dst / MODEL_FILE), "bytes": (dst / MODEL_FILE).stat().st_size}))
print("added", dst, "->", ModelStore(root).get(a.version, a.size))
