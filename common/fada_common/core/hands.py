"""Hand gate (D24): is a hand (bare or gloved) in the work area of the camera image? A PRIVACY layer, NOT a certified safety function"""
from pathlib import Path

from fada_common.core.roi import prepare_for_model


def gpu_device(wanted="auto"):
    """The GPU that PyTorch can really use ("0", or the number given), or None. `wanted` = the device of the models: "cpu" means no GPU at all."""
    if str(wanted) == "cpu":
        return None
    d = "0" if str(wanted) == "auto" else str(wanted)
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        (torch.ones(8, 8, device=f"cuda:{d}") @ torch.ones(8, 8, device=f"cuda:{d}")).sum().item()   # an old card may be listed and still not run
    except Exception:
        return None
    return d


def pick_device(wanted, models_device="auto"):
    """Device of the hand detector. "auto" = the GPU of the models when PyTorch can use it, else the CPU; anything else is used as written."""
    return str(wanted) if str(wanted) != "auto" else (gpu_device(models_device) or "cpu")


class HandDetector:
    def __init__(self, weights, conf=0.25, device="cpu", imgsz=640):
        self.weights, self.conf, self.device, self.imgsz = Path(weights), float(conf), pick_device(device), imgsz
        self.model = None
        self.error = None
        if not self.weights.exists():
            self.error = f"hand weights not found: {self.weights}"
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights))
            import numpy as np
            self._predict(np.zeros((64, 64, 3), np.uint8))   # warm-up
        except Exception as e:
            self.model, self.error = None, f"{type(e).__name__}: {e}"

    def _predict(self, img):
        """On the GPU; if the GPU fails, the CPU takes over for good (the hand gate must not stop because of the GPU)."""
        try:
            return self.model.predict(img, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)
        except Exception:
            if self.device == "cpu":
                raise
            print(f"Hand detector: the GPU failed, using the CPU from now on.", flush=True)
            from ultralytics import YOLO
            self.device, self.model = "cpu", YOLO(str(self.weights))
            return self.model.predict(img, imgsz=self.imgsz, conf=self.conf, device="cpu", verbose=False)

    @property
    def available(self):
        return self.model is not None

    def present(self, img, work_area):
        """True / False, or None if the detector is not available. Only the work area counts (hands outside the table are ignored)."""
        if self.model is None:
            return None
        crop, _, _ = prepare_for_model(img, work_area)
        r = self._predict(crop)[0]
        return len(r.boxes) > 0


class NoHands:
    available = False
    error = "hand detector disabled"

    def present(self, img, work_area):
        return None


def make_hands(cfg, models_device="auto"):
    cfg = cfg or {}
    if not cfg.get("enabled", False):
        return NoHands()
    return HandDetector(cfg["weights"], cfg.get("conf", 0.25), pick_device(cfg.get("device", "cpu"), models_device))
