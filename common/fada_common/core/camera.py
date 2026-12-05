"""Camera sources for POST /v1/detect with source=camera (D3, D5)"""
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


class CameraError(Exception):
    """The camera cannot deliver a frame now (answered as 503 CAMERA_UNAVAILABLE)."""


@dataclass
class Frame:
    color: Image.Image      # RGB
    depth_mm: object        # uint16 array of the same size, or None (2D only)
    K: tuple                # (fx, fy, cx, cy) in pixels, or None when there is no depth


class CameraSource:
    modes = ("camera_2d", "camera_3d")   # what POST /v1/detect source=camera can answer with this camera
    name = "none"

    def status(self):
        """(present, reason). Cheap: called by /v1/health."""
        return False, "no camera configured"

    def capture(self):
        raise CameraError("no camera configured")

    def preview(self):
        """Colour image for the operator's live view (no depth, no detection). Default: a normal capture."""
        return self.capture().color

    def close(self):
        pass


class FolderCamera(CameraSource):
    name = "folder"

    def __init__(self, folder, intrinsics=None):
        self.folder = Path(folder)
        self.files = sorted(p for p in self.folder.glob("*") if p.suffix.lower() in IMAGE_EXT and not p.stem.endswith("_depth")) if self.folder.is_dir() else []
        self.K = tuple(float(v) for v in intrinsics) if intrinsics else None
        self.i = 0

    def status(self):
        return (True, f"test camera: {len(self.files)} images from {self.folder}") if self.files else (False, f"no images in {self.folder}")

    def preview(self):   # the image that the next capture will return
        if not self.files:
            raise CameraError(f"no images in {self.folder}")
        return ImageOps.exif_transpose(Image.open(self.files[self.i % len(self.files)])).convert("RGB")

    def capture(self):
        if not self.files:
            raise CameraError(f"no images in {self.folder}")
        p = self.files[self.i % len(self.files)]
        self.i += 1
        color = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        dp = p.with_name(p.stem + "_depth.png")
        depth = np.asarray(Image.open(dp)).astype(np.uint16) if dp.exists() else None
        if depth is not None and (depth.shape != (color.height, color.width) or self.K is None):
            raise CameraError(f"{dp.name}: the depth map needs the same size as the image and camera.intrinsics in config.yaml")
        return Frame(color, depth, self.K if depth is not None else None)


def find_v4l2(name):
    """Path of the first /dev/videoN whose name contains `name` (case-insensitive), or None. The numbers change between boots, the names do not."""
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        try:
            if name.lower() in (d / "name").read_text().strip().lower():
                return "/dev/" + d.name
        except OSError:
            pass
    return None


class WebcamCamera(CameraSource):
    """Colour only (2D). Reading happens in a thread: a device without a stream (e.g. an idle v4l2loopback) would block a normal read."""
    name = "webcam"
    modes = ("camera_2d",)   # colour only

    def __init__(self, device="/dev/video0", width=None, height=None, wait_s=3.0, idle_s=10.0):
        """idle_s: the device is released (camera light off) after this many seconds without a capture/preview request, and opened again by the next one"""
        self.device, self.size, self.wait_s, self.idle_s = device, (width, height), wait_s, float(idle_s or 0)
        self.cap, self.latest, self.stamp, self.stop, self.thread = None, None, 0.0, False, None
        self.last_use = time.time()
        self.lock = threading.Lock()

    def path(self):
        """`device` is a path (/dev/video0), a number, or a name part (e.g. "UVC WebCam") that is looked up each time."""
        d = self.device
        if isinstance(d, int):
            return d
        if sys.platform == "win32":   # no V4L2 there: OpenCV opens the camera by index (0, 1, ...)
            s = str(d).strip()
            if s.isdigit():
                return int(s)
            return int(s[10:]) if s.startswith("/dev/video") and s[10:].isdigit() else None
        if str(d).startswith("/dev/"):
            return d
        return find_v4l2(str(d))

    def status(self):
        p = self.path()
        if p is None:
            if sys.platform == "win32":
                return False, f"on Windows camera.device must be a number (0, 1, ...), got '{self.device}'"
            return False, f"no video device named '{self.device}'"
        return (True, f"webcam {p}") if isinstance(p, int) or Path(p).exists() else (False, f"{p} does not exist")

    def _open(self):
        import cv2
        p = self.path()
        if p is None:
            return None
        if sys.platform == "win32":   # DirectShow opens faster and more reliably than the default backend for a webcam
            cap = cv2.VideoCapture(p, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(p if isinstance(p, int) else str(p))
        if self.size[0]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        return cap

    def _run(self):
        cap, fails = self._open(), 0
        while not self.stop:
            if self.idle_s and time.time() - self.last_use > self.idle_s:   # nobody asked for an image for a while: release the camera (light off)
                break
            ok, f = cap.read() if cap is not None else (False, None)
            if ok:
                fails = 0
                with self.lock:
                    self.latest, self.stamp = f, time.time()
                continue
            fails += 1
            time.sleep(0.05)
            if fails >= 60:   # about 3 s without a frame (camera unplugged or restarted): open the device again
                if cap is not None:
                    cap.release()
                cap, fails = self._open(), 0
        if cap is not None:
            cap.release()
        with self.lock:
            self.latest = None   # no stale frame is served after the release

    def _ensure_thread(self):
        if self.thread is None or not self.thread.is_alive():
            self.stop, self.latest = False, None
            self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def capture(self):
        self.last_use = time.time()
        self._ensure_thread()
        t0 = time.time()
        while time.time() - t0 < self.wait_s:
            self.last_use = time.time()
            self._ensure_thread()   # the thread may have just ended because of the idle release: start it again
            with self.lock:
                f, st = self.latest, self.stamp
            if f is not None and time.time() - st < 2.0:   # a frame older than 2 s means the stream stopped
                return Frame(Image.fromarray(f[:, :, ::-1].copy(), "RGB"), None, None)
            time.sleep(0.03)
        raise CameraError(f"no frame from {self.device} in {self.wait_s:g} s (is the camera plugged in and not used by another program?)")

    def close(self):
        self.stop = True


class RealSenseCamera(CameraSource):
    name = "realsense"

    def __init__(self, width=1280, height=720, fps=15, timeout_ms=3000, depth_width=None, depth_height=None, sdk_path=None):
        """depth_width/depth_height: size of the DEPTH stream when it differs from the colour"""
        self.size, self.fps, self.timeout_ms = (width, height), fps, timeout_ms
        self.depth_size = (depth_width or width, depth_height or height)
        self.sdk_path = sdk_path
        self.pipe = self.align = None
        self.lock = threading.Lock()   # the preview and a capture must not read the pipeline at the same time

    def _rs(self):
        if self.sdk_path and self.sdk_path not in sys.path:
            sys.path.insert(0, self.sdk_path)   # before site-packages, so this build wins over the pip wheel
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise CameraError("pyrealsense2 is not installed")
        return rs

    def status(self):
        try:
            rs = self._rs()
            n = len(rs.context().query_devices())
        except CameraError as e:
            return False, str(e)
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"
        return (True, "RealSense found") if n else (False, "no RealSense connected")

    def _start(self):
        rs = self._rs()
        if self.pipe is not None:
            return rs
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.size[0], self.size[1], rs.format.rgb8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.depth_size[0], self.depth_size[1], rs.format.z16, self.fps)
        pipe = rs.pipeline()
        try:
            self.profile = pipe.start(cfg)
        except Exception as e:
            raise CameraError(f"could not start the RealSense: {e}")
        self.pipe, self.align = pipe, rs.align(rs.stream.color)
        self.depth_scale_mm = self.profile.get_device().first_depth_sensor().get_depth_scale() * 1000.0   # depth units -> mm
        return rs

    def capture(self):
        with self.lock:
            return self._capture()

    def _capture(self):
        rs = self._start()
        try:
            frames = self.align.process(self.pipe.wait_for_frames(self.timeout_ms))
        except Exception as e:
            self.close()   # a stuck pipeline is restarted at the next request
            raise CameraError(f"no frame from the RealSense: {e}")
        c, d = frames.get_color_frame(), frames.get_depth_frame()
        if not c or not d:
            raise CameraError("the RealSense delivered no colour or depth frame")
        color = Image.fromarray(np.asanyarray(c.get_data()).copy(), "RGB")
        depth = np.clip(np.asanyarray(d.get_data()).astype(np.float64) * self.depth_scale_mm, 0, 65535).astype(np.uint16)
        i = c.profile.as_video_stream_profile().get_intrinsics()   # the colour intrinsics: depth was aligned to colour
        return Frame(color, depth, (i.fx, i.fy, i.ppx, i.ppy))

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.stop()
            except Exception:
                pass
        self.pipe = self.align = None


CAMERAS_DIR = Path(__file__).resolve().parent.parent / "cameras"   # drop-in adapters for other depth cameras: see cameras/README.md


def load_custom(cfg):
    """type: custom"""
    import importlib.util
    mod, cls = cfg.get("module"), cfg.get("class")
    if not mod or not cls:
        raise ValueError("camera.type custom needs `module` (file in common/fada_common/cameras/ without .py, or a path) and `class`")
    path = Path(str(mod))
    if not (path.suffix == ".py" and path.is_absolute()):
        path = CAMERAS_DIR / (str(mod).removesuffix(".py") + ".py")
    if not path.exists():
        raise ValueError(f"camera adapter file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"fpd_camera_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, str(cls)):
        raise ValueError(f"{path.name} has no class {cls!r}")
    cam = getattr(module, str(cls))(**dict(cfg.get("options") or {}))
    for m in ("status", "capture", "close"):
        if not callable(getattr(cam, m, None)):
            raise ValueError(f"{cls} must have a method {m}()")
    if not hasattr(cam, "preview"):   # a minimal adapter does not need its own preview
        cam.preview = lambda: cam.capture().color
    if not hasattr(cam, "name"):
        cam.name = str(cls)
    return cam


def validate_frame(f):
    """The API does not trust an adapter: a frame that breaks the rules is refused with a clear message (503), never given to the model"""
    if not isinstance(f, Frame) or not isinstance(f.color, Image.Image):
        raise CameraError("camera adapter: capture() must return Frame(color=PIL image, depth_mm, K)")
    w, h = f.color.size
    if f.color.mode != "RGB":
        raise CameraError(f"camera adapter: colour must be RGB, got {f.color.mode}")
    if f.depth_mm is None:
        return f   # 2D only
    d = f.depth_mm
    if not isinstance(d, np.ndarray) or d.dtype != np.uint16:
        raise CameraError(f"camera adapter: depth must be a numpy uint16 array in millimetres, got {getattr(d, 'dtype', type(d).__name__)}")
    if d.shape != (h, w):
        raise CameraError(f"camera adapter: depth is {d.shape[1]}x{d.shape[0]} and colour {w}x{h}: align the depth to the colour image")
    k = f.K
    if k is None or len(k) != 4 or not all(np.isfinite(k)) or k[0] <= 0 or k[1] <= 0 or not (0 < k[2] < w) or not (0 < k[3] < h):
        raise CameraError(f"camera adapter: K must be (fx, fy, cx, cy) in pixels of the {w}x{h} colour image, got {k}")
    return f


class AutoCamera(CameraSource):
    """type: auto"""
    name = "auto"

    def __init__(self, candidates):
        self.candidates = candidates   # [(name, camera)] in order of preference
        self.active = None
        self.last = "no camera found"

    @property
    def modes(self):
        return self.active[1].modes if self.active else CameraSource.modes

    def _pick(self):
        if self.active is not None:
            ok, why = self.active[1].status()
            if ok:
                return True, why
            self.active[1].close()
            self.active = None
        why_all = []
        for name, cam in self.candidates:
            ok, why = cam.status()
            if ok:
                self.active = (name, cam)
                return True, why
            why_all.append(f"{name}: {why}")
        self.last = "no camera found (" + "; ".join(why_all) + ")"
        return False, self.last

    def status(self):
        ok, why = self._pick()
        return (True, f"{self.active[0]}: {why}") if ok else (False, why)

    def capture(self):
        ok, why = self._pick()
        if not ok:
            raise CameraError(why)
        return self.active[1].capture()

    def preview(self):
        ok, why = self._pick()
        if not ok:
            raise CameraError(why)
        return self.active[1].preview()

    def close(self):
        for _, cam in self.candidates:
            cam.close()
        self.active = None


def make_camera(cfg):
    """cfg: the `camera` section of config.yaml (or None). A relative `folder` is resolved by load_settings. Default type: realsense."""
    cfg = cfg or {}
    kind = str(cfg.get("type", "realsense"))
    if kind == "none":
        return CameraSource()
    if kind == "folder":
        return FolderCamera(cfg["folder"], cfg.get("intrinsics"))
    if kind == "webcam":
        dev = cfg.get("device", "/dev/video0")
        return WebcamCamera(dev, cfg.get("width"), cfg.get("height"), idle_s=cfg.get("idle_s", 10))
    if kind == "realsense":
        dw, dh = cfg.get("depth_width"), cfg.get("depth_height")
        return RealSenseCamera(int(cfg.get("width", 1280)), int(cfg.get("height", 720)), int(cfg.get("fps", 15)),
                               depth_width=int(dw) if dw else None, depth_height=int(dh) if dh else None, sdk_path=cfg.get("sdk_path"))
    if kind == "auto":   # the cameras in `auto_order`
        made = []
        for n in cfg.get("auto_order") or ["realsense", "oak_d"]:
            sub = dict(cfg, type=n)
            if n == "oak_d":
                sub.update(cfg.get("oak_d") or {})
            made.append((n, make_camera(sub)))
        return AutoCamera(made)
    if kind == "oak_d":   # Luxonis OAK-D / OAK-D Pro
        return load_custom({"module": "oak_d", "class": "OakDCamera", "options": {k: cfg[k] for k in ("width", "height", "fps") if k in cfg}})
    if kind == "custom":
        return load_custom(cfg)
    raise ValueError(f"camera.type must be none, folder, webcam, realsense, oak_d, auto or custom, got {kind!r}")
