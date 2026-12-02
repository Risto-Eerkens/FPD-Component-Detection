"""Adapter for the Luxonis OAK-D / OAK-D Pro (stereo depth, depthai 3.x)"""
import threading
import time

import numpy as np
from PIL import Image

from fada_common.core.camera import CameraError, CameraSource, Frame


class OakDCamera(CameraSource):
    name = "oak_d"

    def __init__(self, width=640, height=480, fps=15, ir_dots=0.5, timeout_s=5.0, warmup_s=3.0):
        self.w, self.h, self.fps, self.ir, self.timeout = int(width), int(height), float(fps), float(ir_dots), float(timeout_s)
        self.warmup = float(warmup_s)   # the automatic exposure needs a few seconds after start (the first frames are too bright)
        self.pipe = None
        self.q_color = self.q_depth = None
        self.K = None
        self.usb = ""
        self.lock = threading.Lock()   # one capture at a time

    def status(self):
        try:
            import depthai as dai
        except ImportError:
            return False, "depthai is not installed (pip install depthai)"
        if self.pipe is not None:
            return True, f"OAK-D running ({self.usb})"
        try:
            n = len(dai.Device.getAllAvailableDevices())
        except Exception as e:
            return False, f"depthai error: {e}"
        return (n > 0), ("OAK-D found" if n else "no OAK-D found (cable, udev rule?)")

    def _open(self):
        import depthai as dai
        try:
            pipe = dai.Pipeline()
            cam = pipe.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            left = pipe.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            right = pipe.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
            stereo = pipe.create(dai.node.StereoDepth)
            left.requestOutput((640, 400), fps=self.fps).link(stereo.left)
            right.requestOutput((640, 400), fps=self.fps).link(stereo.right)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(self.w, self.h)
            stereo.setLeftRightCheck(True)
            q_color = cam.requestOutput((self.w, self.h), dai.ImgFrame.Type.BGR888i, fps=self.fps).createOutputQueue(maxSize=1, blocking=False)
            q_depth = stereo.depth.createOutputQueue(maxSize=1, blocking=False)
            pipe.start()
            dev = pipe.getDefaultDevice()
            self.usb = str(dev.getUsbSpeed()).split(".")[-1]
            try:
                dev.setIrLaserDotProjectorIntensity(self.ir)   # helps on plain surfaces
            except Exception:
                pass
            K = dev.readCalibration().getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, self.w, self.h)
        except Exception as e:
            raise CameraError(f"OAK-D could not start: {e}")
        self.pipe, self.q_color, self.q_depth = pipe, q_color, q_depth
        self.K = (K[0][0], K[1][1], K[0][2], K[1][2])
        time.sleep(self.warmup)

    def _wait(self, q):
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            m = q.tryGet()
            if m is not None:
                return m
            time.sleep(0.01)
        raise CameraError("OAK-D gave no frame")

    def capture(self):
        with self.lock:
            if self.pipe is None:
                self._open()
            try:
                c = self._wait(self.q_color)
                d = self._wait(self.q_depth)
            except CameraError:
                self.close()   # the next call starts again (cable pulled, device lost)
                raise
            color = np.ascontiguousarray(c.getCvFrame()[:, :, ::-1])   # BGR -> RGB
            depth = d.getFrame().astype(np.uint16)                    # millimetres, 0 = no measurement
            if depth.shape != color.shape[:2]:
                raise CameraError(f"depth {depth.shape} and colour {color.shape[:2]} differ in size")
            return Frame(Image.fromarray(color, "RGB"), depth, tuple(float(v) for v in self.K))

    def close(self):
        p, self.pipe = self.pipe, None
        if p is not None:
            try:
                p.stop()
            except Exception:
                pass
