"""Evaluate every trained fold on its held-out display"""
import argparse, csv
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26x-seg")
ap.add_argument("--imgsz", type=int, default=640, help="evaluation image size (training used 640); files get an _i<size> suffix when different")
a = ap.parse_args()
Path("results").mkdir(exist_ok=True)
sfx = "" if a.imgsz == 640 else f"_i{a.imgsz}"

rows = []
for w in sorted(Path("runs", a.model).glob("D*/weights/best.pt")):
    fold = w.parents[1].name
    m = YOLO(str(w)).val(workers=0, imgsz=a.imgsz, data=f"folds/{fold}/data.yaml", split="val", verbose=False).seg  # mask metrics
    for i, c in enumerate(m.ap_class_index):
        p, r, ap50, ap = m.class_result(i)
        rows.append(dict(fold=fold, cls=YOLO(str(w)).names[int(c)], P=p, R=r, AP50=ap50, AP5095=ap))
    print(f"{fold}: mAP50={m.map50:.3f} mAP50-95={m.map:.3f}")

with open(f"results/{a.model}{sfx}_per_fold.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["fold", "cls", "P", "R", "AP50", "AP5095"]); wr.writeheader(); wr.writerows(rows)

with open(f"results/{a.model}{sfx}_summary.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["class", "n_folds", "AP50_mean", "AP50_std", "AP5095_mean", "R_mean"])
    for c in sorted({r["cls"] for r in rows}):
        rs = [r for r in rows if r["cls"] == c]
        wr.writerow([c, len(rs), *(f"{f(v):.3f}" for f, v in [(np.mean, [r['AP50'] for r in rs]), (np.std, [r['AP50'] for r in rs]),
                                                              (np.mean, [r['AP5095'] for r in rs]), (np.mean, [r['R'] for r in rs])])])
tw = Path("runs", a.model, "test", "weights", "best.pt")
if tw.exists():  # final test on the held-out display: report once, do not tune on it
    mt = YOLO(str(tw)).val(workers=0, imgsz=a.imgsz, data="folds/test/data.yaml", split="val", verbose=False).seg
    print(f"TEST (held-out display): mAP50={mt.map50:.3f} mAP50-95={mt.map:.3f}")
    with open(f"results/{a.model}{sfx}_test.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["class", "P", "R", "AP50", "AP5095"])
        for i, c in enumerate(mt.ap_class_index):
            wr.writerow([YOLO(str(tw)).names[int(c)], *(f"{v:.3f}" for v in mt.class_result(i))])
print("Saved results/. Classes present in few folds have unreliable means: read n_folds.")
