"""Train one fold"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True)
ap.add_argument("--model", default="yolo26s-seg.pt")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=0, help="dataloader processes; 0 avoids multiprocessing errors on Python 3.14")
ap.add_argument("--no-amp", action="store_true", help="use if loss becomes NaN (GTX 16xx cards)")
# Augmentation
ap.add_argument("--degrees", type=float, default=45, help="max random rotation in degrees (baseline was 15)")
ap.add_argument("--flipud", type=float, default=0.5, help="probability of vertical flip")
ap.add_argument("--scale", type=float, default=0.5, help="random scale range (+/- fraction)")
ap.add_argument("--copy-paste", type=float, default=0.3, help="copy-paste of segments between images (baseline was 0)")
ap.add_argument("--perspective", type=float, default=0.0, help="small perspective warp (0 to 0.001); keep 0: it lowered mAP50 in the quick test")
ap.add_argument("--shear", type=float, default=0.0, help="shear in degrees; keep 0: it lowered mAP50 in the quick test")
# Other Ultralytics augmentations
ap.add_argument("--mosaic", type=float, default=1.0, help="probability of mosaic (4 images in one)")
ap.add_argument("--close-mosaic", type=int, default=10, help="turn mosaic (and copy-paste, mixup, cutmix) off in the last N epochs")
ap.add_argument("--mixup", type=float, default=0.0)
ap.add_argument("--cutmix", type=float, default=0.0)
ap.add_argument("--erasing", type=float, default=0.4, help="random erasing probability")
ap.add_argument("--fliplr", type=float, default=0.5)
ap.add_argument("--translate", type=float, default=0.1)
ap.add_argument("--hsv-h", type=float, default=0.015)
ap.add_argument("--hsv-s", type=float, default=0.7)
ap.add_argument("--hsv-v", type=float, default=0.4)
ap.add_argument("--noise-p", type=float, default=0.0, help="probability of EACH camera-like effect of augment_extra.py (ISO noise, Gaussian noise, motion blur, JPEG compression, brightness/contrast); 0 = off (as in aug45/V4)")
ap.add_argument("--flare-p", type=float, default=0.0, help="probability of a random sun/lamp flare (augment_extra.py); 0 = off")
ap.add_argument("--shadow-p", type=float, default=0.0, help="probability of a random shadow; 0 = off")
ap.add_argument("--fog-p", type=float, default=0.0, help="probability of a random haze; 0 = off")
ap.add_argument("--tag", default="", help="suffix for the output folder so the baseline is NOT overwritten (e.g. --tag aug45)")
a = ap.parse_args()

out = Path(a.model).stem + (f"_{a.tag}" if a.tag else "")
extra = {}
if max(a.noise_p, a.flare_p, a.shadow_p, a.fog_p) > 0:
    from augment_extra import extra_augmentations
    extra["augmentations"] = extra_augmentations(a.noise_p, a.flare_p, a.shadow_p, a.fog_p)
YOLO(a.model).train(
    mosaic=a.mosaic, close_mosaic=a.close_mosaic, mixup=a.mixup, cutmix=a.cutmix, erasing=a.erasing, fliplr=a.fliplr, translate=a.translate,
    hsv_h=a.hsv_h, hsv_s=a.hsv_s, hsv_v=a.hsv_v, **extra,
    data=f"folds/{a.fold}/data.yaml", epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, workers=a.workers, amp=not a.no_amp,
    project=str(Path("runs").resolve() / out), name=a.fold, exist_ok=True, patience=30,
    flipud=a.flipud, degrees=a.degrees,  
    scale=a.scale, copy_paste=a.copy_paste, perspective=a.perspective, shear=a.shear,
)
