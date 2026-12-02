"""Try the detection core on one photo. Run from the repository root"""
import argparse
import csv
import json
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from PIL import Image, ImageDraw

from fada_common.settings import load_settings
from fada_common.core.detector import Detector

ap = argparse.ArgumentParser()
ap.add_argument("photo")
ap.add_argument("--model", default="auto")
ap.add_argument("--conf", type=float, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

name = Path(a.photo).name
for listing in ("metadata.csv", "../Dataset_V5/display_ids.csv"):
    if Path(listing).exists():
        for r in csv.DictReader(open(listing)):
            if r["image"] == name and r["display_id"] == "D7":
                sys.exit("This photo belongs to D7 (final test display): not allowed.")
d = Detector(load_settings())
img = Image.open(a.photo).convert("RGB")
out = d.detect(img, a.model, a.conf)
short = {**out, "objects": [{k: v for k, v in o.items() if k != "polygon"} | {"polygon_points": len(o["polygon"])} for o in out["objects"]]}
print(json.dumps(short, indent=1))
if a.out:
    dr = ImageDraw.Draw(img)
    for o in out["objects"]:
        col = "red" if o["class"] in d.cfg.hazard_classes else ("orange" if o["review"] else "lime")
        dr.polygon([tuple(p) for p in o["polygon"]], outline=col, width=3)
        dr.text(tuple(o["polygon"][0]), f"{o['class']} {o['confidence']:.2f}", fill=col)
    img.save(a.out)
    print("saved", a.out)
