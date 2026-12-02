"""TEMPLATE for a new depth camera: copy this file, rename the class, fill in the three marked places"""
import numpy as np
from PIL import Image

from fada_common.core.camera import CameraError, CameraSource, Frame


class MyDepthCamera(CameraSource):
    name = "my_camera"          # shown in GET /v1/health

    def __init__(self, width=1280, height=720, fps=15):
        self.width, self.height, self.fps = width, height, fps
        self.dev = None         # open the camera lazily in capture(): start-up must not fail when the camera is unplugged

    def status(self):
        # e.g. return (len(sdk.list_devices()) > 0, "my_camera found")
        return False, "not implemented"

    def capture(self):
        if self.dev is None:
            raise CameraError("camera adapter not implemented")
        color_rgb = ...         # numpy (H, W, 3) uint8, RGB
        depth_mm = ...          # numpy (H, W) uint16, millimetres, aligned to the colour image
        fx, fy, cx, cy = ...    # colour intrinsics
        return Frame(Image.fromarray(color_rgb, "RGB"), depth_mm, (fx, fy, cx, cy))

    def close(self):
        self.dev = None

    # Optional: preview() = a colour image for the operator's live view, WITHOUT depth (cheaper)
