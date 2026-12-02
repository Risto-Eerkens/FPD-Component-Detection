"""Train a YOLO26 nano hand detector (one class `hand`). Run from the repository root after prepare_hands.py"""
import argparse
import random
from pathlib import Path

from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--n-train", type=int, default=4000, help="random training images (0 = all 18776)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="nano_test")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    root = Path("hands/data").resolve()
    train = sorted((root / "images" / "train").glob("*.*"))
    if a.n_train:
        random.Random(0).shuffle(train)
        train = train[:a.n_train]
    lst = Path(f"hands/train_{a.n_train or 'all'}.txt")
    lst.write_text("\n".join(str(p) for p in train) + "\n")
    yaml = Path(f"hands/hands_{a.n_train or 'all'}.yaml")
    yaml.write_text(f"path: {root}\ntrain: {lst.resolve()}\nval: {Path('hands/val_small.txt').resolve()}\nnames:\n  0: hand\n")
    YOLO(a.model).train(data=str(yaml.resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, amp=False, workers=4,
                        project=str(Path("hands/runs").resolve()), name=a.name, exist_ok=True, patience=10, plots=False)


if __name__ == "__main__":  # required: on Python 3.14 DataLoader workers re-import this file
    main()
