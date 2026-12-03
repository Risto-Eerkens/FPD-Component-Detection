"""Download the Ultralytics Hand Keypoints dataset (AGPL-3.0, one class `hand`) and turn it into a DETECTION dataset"""
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip"
ROOT = Path("hands/data")
ROOT.mkdir(parents=True, exist_ok=True)
zp = ROOT / "hand-keypoints.zip"
if not zp.exists():
    print("downloading", URL)
    urllib.request.urlretrieve(URL, zp)
if not (ROOT / "images").exists() and not (ROOT / "hand-keypoints").exists():
    with zipfile.ZipFile(zp) as z:
        z.extractall(ROOT)
D = ROOT if (ROOT / "images").exists() else ROOT / "hand-keypoints"   # the zip unpacks images/ and labels/ directly
if not (D / "labels_pose").exists():
    shutil.copytree(D / "labels", D / "labels_pose")
n = 0
for f in (D / "labels_pose").rglob("*.txt"):
    out = D / "labels" / f.relative_to(D / "labels_pose")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(" ".join(l.split()[:5]) + "\n" for l in f.read_text().splitlines() if l.strip()))
    n += 1
print(f"{n} label files converted to boxes")
val = sorted((D / "images" / "val").glob("*.*"))
random.Random(0).shuffle(val)
Path("hands/val_small.txt").write_text("\n".join(str(p.resolve()) for p in val[:1000]) + "\n")
Path("hands/hands.yaml").write_text(
    f"path: {D.resolve()}\ntrain: images/train\nval: {Path('hands/val_small.txt').resolve()}\nnames:\n  0: hand\n")
print("train images:", len(list((D / "images" / "train").glob("*.*"))), "| val subset: 1000 | yaml: hands/hands.yaml")
