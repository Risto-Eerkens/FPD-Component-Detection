"""Train the YOLO26 nano hand detector on mixed data (bare and gloved hands)"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="nano_gloves")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    YOLO(a.model).train(data=str(Path("hands/hands_mixed.yaml").resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, amp=False, workers=4,
                        project=str(Path("hands/runs").resolve()), name=a.name, exist_ok=True, patience=10, plots=False, seed=0, deterministic=False,
                        hsv_h=0.10, hsv_s=0.7, hsv_v=0.4, degrees=30, flipud=0.5, fliplr=0.5)


if __name__ == "__main__":  # required: on Python 3.14 DataLoader workers re-import this file
    main()
