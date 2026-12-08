"""Load and validate config.yaml and classes.yaml. Plain dataclasses, no extra dependency besides PyYAML."""
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from fada_common.env import load_env

from fada_common.core.roi import WorkArea, parse_work_area

ENV_OVERRIDES = {"FADA_CENTRAL_URL": (("central",), "url"), "CVAT_URL": (("admin", "cvat"), "url"), "CVAT_PUBLIC_URL": (("admin", "cvat"), "public_url"),
                 "CVAT_NUCTL": (("admin", "cvat"), "nuctl"), "CVAT_DIR": (("admin", "cvat"), "dir"), "FADA_DEVICE": ((), "device")}
COMMON_DIR = Path(__file__).resolve().parent
BOX_CLASSES = ("monitor_assembly", "lcd_glass", "front_bezel", "rear_cover", "light_guide_plate", "optical_films")
DEFAULT_CLASSES = COMMON_DIR / "classes.yaml"   # the 21 classes (append only): one file shared by the client and the server


@dataclass(frozen=True)
class Thresholds:
    detect_conf_default: float
    slider_default: float
    review_below: float
    hazard_conf: float


@dataclass(frozen=True)
class Limits:
    request_timeout_s: float
    speed_max_seconds: float
    speed_safety: float
    retention_days: int
    speed_window: int = 5         # how many recent real inference times per model are kept
    speed_window_s: float = 300.0
    retime_s: float = 300.0
    retime_idle_s: float = 30.0
    auto_max_seconds: float = 3.0  # model auto: x while its estimated time fits this, else s (time only)


@dataclass(frozen=True)
class PoseCfg:
    erode_px: int
    min_points: int
    min_depth_m: float
    max_depth_m: float
    trim_m: float
    min_mid_extent_m: float
    axis_ratio_min: float


@dataclass(frozen=True)
class PlyCfg:
    poor_fit_error: float
    max_fit_error: float


@dataclass(frozen=True)
class ModelCfg:
    name: str
    version: str
    weights: Path


@dataclass(frozen=True)
class Settings:
    thresholds: Thresholds
    limits: Limits
    pose: PoseCfg
    hazard_classes: tuple
    ply: PlyCfg
    camera_defaults: dict   # (width, height) -> (fx, fy, cx, cy)
    models: dict            # size ("s", "x") -> ModelCfg
    device: str
    classes: tuple          # class names, index = id
    classes_version: int
    data_dir: Path
    stations_file: Path
    hands: dict = None                 # `hands` section of config.yaml (hand gate, core/hands.py)
    auto_capture: dict = None          # timings of the operator's automatic capture (read by the client)
    camera: dict = None                # `camera` section of config.yaml, see core/camera.py
    work_area: WorkArea = WorkArea()   # none | roi | markers (D13, D15), see core/roi.py
    admin: dict = None                 # `admin` section: login of the central server's admin pages (app/admin.py)
    central: dict = None               # `central` section
    box_classes: tuple = ()            # rectangular parts that also get a rotated bounding box


def _hands_cfg(h, base):
    h = dict(h or {})
    if "weights" in h:
        h["weights"] = str((base / h["weights"]).resolve())
    return h


def _camera_cfg(cam, base):
    cam = dict(cam or {})
    if "folder" in cam:
        cam["folder"] = str((base / cam["folder"]).resolve())   # relative to config.yaml
    return cam


def load_classes(path):
    """Return (names indexed by id, version). Ids must be 0..n-1 in order and names unique (append-only rule)."""
    d = yaml.safe_load(Path(path).read_text())
    items = d["classes"]
    ids = [c["id"] for c in items]
    if ids != list(range(len(items))):
        raise ValueError(f"class ids must be 0..{len(items) - 1} in order (append only), got {ids}")
    names = [c["name"] for c in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate class names in classes.yaml")
    return tuple(names), int(d["version"])


def load_settings(config_path=None):
    """config_path: the config.yaml of the client or the server. Default: the file named by the environment variable FADA_CONFIG, else ./config.yaml."""
    config_path = Path(config_path or os.environ.get("FADA_CONFIG") or "config.yaml").resolve()
    load_env()   # .env: secrets and machine values (see env.py)
    c = yaml.safe_load(config_path.read_text())
    for key, (section, name) in ENV_OVERRIDES.items():   # a value in the environment / .env replaces the one in config.yaml
        if os.environ.get(key):
            node = c
            for part in section:
                node = node.setdefault(part, {})
            node[name] = os.environ[key]
    t = c["thresholds"]
    for k, v in t.items():
        if not 0 < float(v) <= 1:
            raise ValueError(f"threshold {k} must be in (0, 1], got {v}")
    names, version = load_classes(config_path.parent / c["paths"]["classes"] if c["paths"].get("classes") else DEFAULT_CLASSES)
    hazard = tuple(c["hazard_classes"])
    missing = [h for h in hazard if h not in names]
    if missing:
        raise ValueError(f"hazard classes not in classes.yaml: {missing}")
    box = tuple(n for n in c.get("box_classes", BOX_CLASSES) if n in names)   # a station config written before this key keeps the default
    lim = c["limits"]
    limits = Limits(float(lim["request_timeout_s"]), float(lim["speed_max_seconds"]), float(lim["speed_safety"]), int(lim["retention_days"]), int(lim.get("speed_window", 5)), float(lim.get("speed_window_s", 300)), float(lim.get("retime_s", 300)), float(lim.get("retime_idle_s", 30)), float(lim.get("auto_max_seconds", 3.0)))
    base = config_path.parent
    models = {k: ModelCfg(v["name"], str(v["version"]), (base / v["weights"]).resolve()) for k, v in c["models"].items()}
    pc = c["pose"]
    pose = PoseCfg(int(pc["erode_px"]), int(pc["min_points"]), float(pc["min_depth_m"]), float(pc["max_depth_m"]), float(pc["trim_m"]), float(pc["min_mid_extent_m"]), float(pc["axis_ratio_min"]))
    cams = {tuple(int(x) for x in k.split("x")): (float(v["fx"]), float(v["fy"]), float(v["cx"]), float(v["cy"])) for k, v in c.get("camera_defaults", {}).items()}
    return Settings(Thresholds(**{k: float(v) for k, v in t.items()}), limits, pose, hazard, PlyCfg(float(c["ply"]["poor_fit_error"]), float(c["ply"]["max_fit_error"])), cams, models, str(c.get("device", "auto")), names, version,
                    base / c["paths"]["data_dir"], base / c["paths"]["stations"], _hands_cfg(c.get("hands"), base), dict(c.get("auto_capture") or {}), _camera_cfg(c.get("camera"), base), parse_work_area(c.get("work_area")), dict(c.get("admin") or {}), dict(c.get("central") or {}), box)
