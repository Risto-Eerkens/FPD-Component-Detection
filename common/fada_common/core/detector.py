"""Detection core, shared by the API and (later) the operator app"""
import os
import platform
import collections
import statistics
import time

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

HAZARD_MESSAGE = "Mercury lamp detected: follow safe-handling procedure"


def rotated_box(poly):
    """The smallest rotated rectangle around a mask polygon: 4 [x, y] corners, clockwise on screen, starting near the top left."""
    pts = cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, dtype=np.float32)))
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]   # image y points down, so a growing angle is clockwise on screen
    pts = np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)
    return [[int(round(float(x))), int(round(float(y)))] for x, y in pts]


class ModelUnavailable(Exception):
    """Requested model is not loaded (missing weights or too slow for this PC). The API maps it to 409 MODEL_UNAVAILABLE."""


def hw_info():
    h = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count() or 0, "ram_gb": None, "avx2": None,
         "gpu": None, "vram_gb": None}
    try:
        seen = False
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name") and not seen:
                h["cpu"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not seen:
                h["avx2"] = " avx2" in line; seen = True
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                h["ram_gb"] = round(int(line.split()[1]) / 1e6, 1); break
    except OSError:
        pass
    if h["ram_gb"] is None:   # no /proc (Windows, macOS): psutil is installed with ultralytics
        try:
            import psutil
            h["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        except Exception:
            pass
    if platform.system() == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                h["cpu"] = " ".join(winreg.QueryValueEx(k, "ProcessorNameString")[0].split())
        except Exception:
            pass
    if h["avx2"] is None:     # no /proc/cpuinfo: ask PyTorch which instruction set it uses (AVX2, AVX512, ...)
        try:
            import torch
            h["avx2"] = torch.backends.cpu.get_cpu_capability().upper() in ("AVX2", "AVX512")
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            h["gpu"], h["vram_gb"] = p.name, round(p.total_memory / 1e9, 1)
    except Exception:
        pass
    return h


class Detector:
    def __init__(self, settings, require_model=True):
        """require_model=False: the central server starts without weights"""
        self.cfg = settings
        self.device = None if settings.device == "auto" else settings.device
        self.hw = hw_info()
        # where the models run: `device` of config.yaml
        self.hw["inference"] = "cpu" if (self.device == "cpu" or (self.device is None and not self.hw.get("gpu"))) else "gpu"
        self.models, self.est_s, self.unavailable, self.warnings = {}, {}, {}, []
        self.blocked = {}        # size -> loaded model that was too slow at start-up
        self.last_used = 0.0     # time.monotonic() of the last detect(): the retime only runs when the API is idle
        self.recent = {"s": collections.deque(maxlen=settings.limits.speed_window), "x": collections.deque(maxlen=settings.limits.speed_window)}   # (time.monotonic(), seconds) of real requests
        for size in ("s", "x"):
            self._load(size)
        if require_model and "s" not in self.models and "x" not in self.models:
            raise RuntimeError(f"no model usable: {self.unavailable}")

    def _time(self, m):
        """Median warm time of one photo (seconds). The first call is the warm-up: cold start is much slower."""
        img = (np.random.rand(720, 1280, 3) * 255).astype("uint8")
        m.predict(img, verbose=False, device=self.device)
        ts = []
        for _ in range(3):
            t = time.perf_counter(); m.predict(img, verbose=False, device=self.device); ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    def _load(self, size):
        mc = self.cfg.models.get(size)
        if mc is None or not mc.weights.exists():
            self.unavailable[size] = "weights not found"
            return
        m = YOLO(str(mc.weights))
        if tuple(m.names[i] for i in range(len(m.names))) != self.cfg.classes:
            raise ValueError(f"class names of model {size} differ from classes.yaml (version {self.cfg.classes_version})")
        est = self._time(m) * self.cfg.limits.speed_safety
        self.est_s[size] = round(est, 2)
        if size == "x" and est > self.cfg.limits.speed_max_seconds:
            self.unavailable[size] = f"estimated {est:.1f} s per photo, above the {self.cfg.limits.speed_max_seconds:g} s limit"
            self.blocked[size] = m
            return
        if size == "s" and est > self.cfg.limits.speed_max_seconds:   # the small model is never blocked: warn instead
            self.warnings.append("low_productivity")
        self.models[size] = m

    def load_candidate(self, path):
        """A model file received from the server: loads it next to the running ones (no lock needed), checks the class list and runs test images"""
        m = YOLO(str(path))
        if tuple(m.names[i] for i in range(len(m.names))) != self.cfg.classes:
            raise ValueError(f"the class names of the new model differ from the class list of this station (version {self.cfg.classes_version})")
        return m, self._time(m) * self.cfg.limits.speed_safety

    def replace(self, size, mc, model, est):
        """Switches one size to a new model. Call it holding the inference lock. The speed rules are those of the start-up (a slow large model is blocked)."""
        self.cfg.models[size] = mc
        self.est_s[size] = round(est, 2)
        self.recent[size].clear()
        self.models.pop(size, None); self.blocked.pop(size, None); self.unavailable.pop(size, None)
        slow = est > self.cfg.limits.speed_max_seconds
        if size == "x" and slow:
            self.unavailable[size] = f"estimated {est:.1f} s per photo, above the {self.cfg.limits.speed_max_seconds:g} s limit"
            self.blocked[size] = model
            return
        if size == "s":
            self.warnings[:] = [w for w in self.warnings if w != "low_productivity"] + (["low_productivity"] if slow else [])
        self.models[size] = model

    def retime(self, size, runs=2):
        """Measure a blocked model again (the start-up measurement can be bad: PC busy, hot, throttled)"""
        m = self.blocked.get(size)
        if m is None:
            return False
        img = (np.random.rand(720, 1280, 3) * 255).astype("uint8")
        ts = []
        for _ in range(runs):   # the model is already warm: no warm-up call
            t = time.perf_counter(); m.predict(img, verbose=False, device=self.device); ts.append(time.perf_counter() - t)
        est = statistics.median(ts) * self.cfg.limits.speed_safety
        self.est_s[size] = round(est, 2)
        if est > self.cfg.limits.speed_max_seconds:
            self.unavailable[size] = f"estimated {est:.1f} s per photo, above the {self.cfg.limits.speed_max_seconds:g} s limit (measured again)"
            return False
        self.models[size] = m
        self.unavailable.pop(size, None)
        del self.blocked[size]
        return True

    def recent_s(self, size, now=None):
        """Median of the recent REAL inference times of this model, x speed_safety, or None (fewer than 2 samples younger than speed_window_s)."""
        now = time.monotonic() if now is None else now
        ts = [t for at, t in self.recent[size] if now - at <= self.cfg.limits.speed_window_s]
        return statistics.median(ts) * self.cfg.limits.speed_safety if len(ts) >= 2 else None

    def current_est(self, size):
        """What the speed check uses now: the recent real times if there are enough, else the start-up measurement."""
        r = self.recent_s(size)
        return r if r is not None else self.est_s.get(size)

    X_OVER_S = 6.4   # x takes about 6.4 times as long as s (measured 0.14 s / 0.89 s on a Ryzen 5 5600H and 0.5 s / 3.2 s on an i3-4005U)

    def recommended_size(self):
        """The model this PC should use: x while its estimated time fits auto_max_seconds (the rule of model auto), else s. With only s loaded, x is estimated from s."""
        est = self.current_est("x")
        if est is None and self.current_est("s") is not None:
            est = self.current_est("s") * self.X_OVER_S
        return "x" if est is not None and est <= self.cfg.limits.auto_max_seconds else "s"

    def pick(self, requested="auto"):
        if not self.models:
            raise ModelUnavailable(f"no model is installed on this server: {self.unavailable}")
        if requested in ("s", "x"):
            if requested not in self.models:
                raise ModelUnavailable(f"model {requested} unavailable: {self.unavailable.get(requested, 'not loaded')}")
            return requested
        if requested != "auto":
            raise ValueError("model must be auto, s or x")
        if "x" in self.models and "s" in self.models:   # time only: x while its estimate (x speed_safety) fits auto_max_seconds
            est = self.current_est("x")
            return "x" if est is not None and est <= self.cfg.limits.auto_max_seconds else "s"
        return "s" if "s" in self.models else "x"

    def health(self):
        return {"hardware": self.hw, "warnings": self.warnings, "models": {
            s: {"available": s in self.models, "version": self.cfg.models[s].version if s in self.cfg.models else None,
                "estimated_s_per_photo": self.est_s.get(s), "recent_s_per_photo": None if self.recent_s(s) is None else round(self.recent_s(s), 2), "reason": self.unavailable.get(s)} for s in ("s", "x")}}

    def detect(self, image, model="auto", conf=None):
        """image: PIL RGB. Returns the answer body without the request fields (request_id, timestamp, station_id, mode)"""
        th = self.cfg.thresholds
        conf = th.detect_conf_default if conf is None else float(conf)
        if not 0 < conf <= 1:
            raise ValueError("conf must be in (0, 1]")
        self.last_used = time.monotonic()
        size = self.pick(model)
        warnings = list(self.warnings)
        if model == "auto" and size == "s" and "x" in self.models:
            warnings.append("auto_model_downgraded")   # auto would have used x, but its recent real times are above the limit
        elif model == "auto" and len(self.models) == 1:   # only one model is loaded: say so when it is not the one this PC should use
            rec = self.recommended_size()
            if size == "s" and rec == "x" and self.unavailable.get("x") == "weights not found":
                warnings.append("only_small_model_available")   # this PC is fast enough for x, but x has no weights here
            elif size == "x" and rec == "s":
                warnings.append("recommended_model_unavailable")   # x is too slow here for the auto rule, and s has no weights
        mc = self.cfg.models[size]
        t = time.perf_counter()
        r = self.models[size].predict(image, conf=min(conf, th.hazard_conf), verbose=False, device=self.device)[0]
        ms = (time.perf_counter() - t) * 1000
        self.recent[size].append((time.monotonic(), ms / 1000))
        if ms / 1000 > self.cfg.limits.speed_max_seconds:
            warnings.append("slow_inference")   # this request alone took longer than the limit
        objects = []
        for i in range(len(r.boxes)):
            name = self.cfg.classes[int(r.boxes.cls[i])]
            score = float(r.boxes.conf[i])
            if score < (th.hazard_conf if name in self.cfg.hazard_classes else conf):
                continue
            poly = r.masks.xy[i] if r.masks is not None else []
            if len(poly) < 3:
                continue
            objects.append({"id": len(objects) + 1, "class": name, "confidence": round(score, 3), "review": score < th.review_below,
                            "polygon": [[int(round(x)), int(round(y))] for x, y in poly]})
            if name in self.cfg.box_classes:   # rectangular parts: also a box, for cutting with a saw
                objects[-1]["box"] = rotated_box(poly)
        haz = sorted({o["class"] for o in objects if o["class"] in self.cfg.hazard_classes})
        n_haz = sum(o["class"] in self.cfg.hazard_classes for o in objects)
        return {"model": {"name": mc.name, "version": mc.version, "size": size},
                "timing_ms": {"inference": round(ms, 1), "total": round(ms, 1)},
                "hazard": {"present": bool(haz), "classes": haz, "count": n_haz, "message": HAZARD_MESSAGE if haz else ""},
                "warnings": warnings, "objects": objects}
