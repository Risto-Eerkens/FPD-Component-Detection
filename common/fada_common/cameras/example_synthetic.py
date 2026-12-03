"""Example adapter WITHOUT hardware: a synthetic aligned colour + depth pair (a flat panel at 1.0 m on a table at 1.2 m)"""
import numpy as np
from PIL import Image

from fada_common.core.camera import CameraSource, Frame


class SyntheticCamera(CameraSource):
    name = "synthetic"

    def __init__(self, width=640, height=480, fx=615.6, noise_mm=2.0):
        self.w, self.h, self.fx, self.noise = int(width), int(height), float(fx), float(noise_mm)
        self.n = 0

    def status(self):
        return True, "synthetic test camera (no hardware)"

    def capture(self):
        self.n += 1
        rng = np.random.default_rng(self.n)
        w, h = self.w, self.h
        color = np.full((h, w, 3), (70, 80, 90), np.uint8)
        depth = np.full((h, w), 1200, np.float64)   # the table, 1.2 m
        x0, x1, y0, y1 = w // 5, 4 * w // 5, h // 5, 4 * h // 5
        color[y0:y1, x0:x1] = (200, 200, 205)        # the panel: its edges are in the colour image AND in the depth map (aligned)
        depth[y0:y1, x0:x1] = 1000
        color = np.clip(color + rng.normal(0, 3, color.shape), 0, 255).astype(np.uint8)   # sensor noise, so two frames are never identical
        depth = np.clip(depth + rng.normal(0, self.noise, depth.shape), 0, 65535).astype(np.uint16)
        return Frame(Image.fromarray(color, "RGB"), depth, (self.fx, self.fx, w / 2, h / 2))

    def close(self):
        pass
