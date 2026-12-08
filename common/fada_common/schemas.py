"""Response models, written from D18 (also the source of the OpenAPI file)."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from fada_common import examples as ex


class ModelInfo(BaseModel):
    name: str
    version: str
    size: str = Field(description="s or x")


class Timing(BaseModel):
    inference: float = Field(description="model time, ms")
    pose: Optional[float] = Field(None, description="pose computation, ms (3D only)")
    total: float = Field(description="whole request, ms")


class Hazard(BaseModel):
    present: bool
    classes: list[str]
    count: int
    message: str


class Pose(BaseModel):
    centroid_m: Optional[list[float]] = Field(None, description="x right, y down, z forward, metres, camera frame")
    axes: Optional[list[list[float]]] = Field(None, description="rows: x (major axis), y, z (towards the camera)")
    size_m: Optional[list[float]] = Field(None, description="extent along x, y, z")
    valid_points: int
    quality: str = Field(description="ok | unstable_axes | low_points | no_depth")


class DetectedObject(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    id: int
    class_: str = Field(alias="class")
    confidence: float
    review: bool = Field(description="confidence below the review threshold (config.yaml)")
    polygon: list[list[int]] = Field(description="[[x, y], ...] in pixels of the image sent")
    box: Optional[list[list[int]]] = Field(None, description="rectangular parts only (box_classes in config.yaml): 4 [x, y] corners of the smallest rotated rectangle around the mask, clockwise from near the top left, pixels of the image sent")
    box_m: Optional[list[list[float]]] = Field(None, description="3D mode only, for objects with a box: the 4 corners in metres on the plane of the part, camera frame, same order; approximate")
    pose: Optional[Pose] = Field(None, description="3D mode only")


class DetectResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "request_id": "a1b2c3d4e5f6", "timestamp": "2026-11-15T10:15:30Z", "station_id": "posto-01", "mode": "upload_3d",
        "model": {"name": "yolo26x-seg", "version": "2026-11-18", "size": "x"},
        "timing_ms": {"inference": 640.0, "pose": 90.0, "total": 760.0},
        "hazard": {"present": True, "classes": ["backlight_strip"], "count": 1, "message": "Mercury lamp detected: follow safe-handling procedure"},
        "warnings": ["default_intrinsics"],
        "objects": [{"id": 1, "class": "main_board", "confidence": 0.87, "review": False,
                     "polygon": [[412, 230], [480, 232], [478, 300], [410, 298]],
                     "pose": {"centroid_m": [0.021, -0.043, 0.512], "axes": [[0.99, 0.01, 0.0], [0.01, -0.99, 0.0], [0.0, 0.0, -1.0]],
                              "size_m": [0.18, 0.11, 0.004], "valid_points": 8421, "quality": "ok"}},
                    {"id": 2, "class": "lcd_glass", "confidence": 0.91, "review": False,
                     "polygon": [[300, 120], [700, 124], [696, 380], [298, 375]], "box": [[300, 120], [700, 123], [698, 380], [298, 377]],
                     "box_m": [[-0.186, -0.133, 0.55], [0.171, -0.13, 0.55], [0.169, 0.1, 0.55], [-0.188, 0.097, 0.55]]}]}})
    request_id: str
    timestamp: str
    station_id: str
    mode: str
    model: ModelInfo
    timing_ms: Timing
    hazard: Hazard
    warnings: list[str]
    objects: list[DetectedObject]


class ErrorBody(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.ERROR_BODY})
    error: str
    message: str


class ModelHealth(BaseModel):
    available: bool
    version: Optional[str]
    estimated_s_per_photo: Optional[float] = Field(description="measured once at start-up (warm, x speed_safety)")
    recent_s_per_photo: Optional[float] = Field(None, description="median of the last real inference times (x speed_safety), null until 2 recent requests; the speed check uses it when present")
    reason: Optional[str]


class Health(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.HEALTH})
    status: str
    api_version: str
    modes: list[str] = Field(description="input modes available now: upload_2d, upload_3d, and camera_2d / camera_3d when a camera is present (the same names as the `mode` of POST /v1/detect)")
    camera: dict
    hardware: dict
    models: dict[str, ModelHealth]
    warnings: list[str]


class HazardConfirmIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.HAZARD_CONFIRM_IN})
    request_id: str = Field(description="request_id of the /v1/detect answer that raised the alert")
    decision: str = Field(description="confirmed | confirmed_not_accessible | false_alarm")
    note: Optional[str] = Field(None, max_length=500)


class HazardConfirmOut(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.HAZARD_CONFIRM_OUT})
    recorded: bool
    decision_id: int


class DisplayCompleteIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.DISPLAY_COMPLETE_IN})
    display_id: Optional[str] = Field(None, max_length=40, description="optional label of the display; only for the engineer, not used for counting and not the dataset display number")


class DisplayCompleteOut(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.DISPLAY_COMPLETE_OUT})
    recorded: bool
    event_id: int
    timestamp: str = Field(description="UTC time of the event (ISO 8601)")


class DatasetAddOut(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.DATASET_ADD_OUT})
    saved: bool
    sample_id: str
    polygons: int
    pending_samples: int = Field(description="samples waiting for the engineer's review (all of them for now)")
    warnings: list[str] = Field(description="no_labels: the photo was saved without polygons (a negative sample)")
    server: Optional[str] = Field(None, description="station only: waiting (the photo is sent after /v1/display/complete)")
    server_message: Optional[str] = Field(None, description="why it is waiting")


class ReportIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.REPORT_IN})
    request_id: str
    type: str = Field(description="lamp_not_detected | wrong_class | wrong_pose | other")
    note: Optional[str] = Field(None, max_length=500)


class ReportOut(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.REPORT_OUT})
    recorded: bool
    report_id: int
    engineer_notified: bool = Field(description="true for lamp_not_detected: the engineer must be notified at once (admin interface, later phase)")
