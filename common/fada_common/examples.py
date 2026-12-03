"""Examples for the OpenAPI file: one answer per route, one example per error code, and one curl per route"""

HEALTH = {
    "status": "ok", "api_version": "v1", "modes": ["upload_2d", "upload_3d", "camera_2d", "camera_3d"],
    "camera": {"present": True, "type": "realsense", "reason": None, "hands_detector": True,
               "auto_capture": {"no_hands_s": 1.0, "warn_hands_s": 4.0, "still_diff": 4.0}},
    "hardware": {"cpu": "AMD Ryzen 5 5600H", "cores": 12, "ram_gb": 15.0, "avx2": True, "gpu": None, "vram_gb": None, "inference": "cpu"},
    "models": {
        "s": {"available": True, "version": "v3-D1w", "estimated_s_per_photo": 0.15, "recent_s_per_photo": 0.12, "reason": None},
        "x": {"available": True, "version": "v3-D4v3", "estimated_s_per_photo": 0.89, "recent_s_per_photo": None, "reason": None}},
    "warnings": [],
}

HAZARD_CONFIRM_IN = {"request_id": "a1b2c3d4e5f6", "decision": "confirmed_not_accessible", "note": "lamp still under the plastic cover"}
HAZARD_CONFIRM_OUT = {"recorded": True, "decision_id": 7}

REPORT_IN = {"request_id": "a1b2c3d4e5f6", "type": "lamp_not_detected", "note": "a lamp is visible at the left edge"}
REPORT_OUT = {"recorded": True, "report_id": 3, "engineer_notified": True}

DISPLAY_COMPLETE_IN = {"display_id": "bench 3, display 2"}
DISPLAY_COMPLETE_OUT = {"recorded": True, "event_id": 12, "timestamp": "2026-11-20T16:30:05Z"}

STATION_READY_IN = {"ready": True, "model": {"name": "yolo26s-seg", "version": "v3-D1w", "sha256": "9f2c5e0b1d7a4c63a8f0e2b94d1c7a5e3b6f8d0a2c4e6f81a3b5c7d9e0f2a4b6"}, "free_mb": 20480}
STATION_READY_OUT = {"recorded": True, "poll_seconds": 30,
                     "command": {"id": 4, "action": "install", "model": {"name": "yolo26s-seg", "version": "v4-final", "size": "s", "sha256": "1b2c3d4e5f60718293a4b5c6d7e8f9012a3b4c5d6e7f8091a2b3c4d5e6f70819", "bytes": 21470000},
                                 "signature": "5d41402abc4b2a76b9719d911017c592a4c0f6e1d3b2a99887766554433221100", "download": "/v1/station/command/4/model", "queued": 0, "pending": [{"id": 4, "action": "install", "size": "s", "version": "v4-final"}]}}
STATION_RESULT_IN = {"status": "failed", "detail": "the SHA-256 of the downloaded file does not match the order"}
STATION_RESULT_OUT = {"recorded": True, "status": "failed"}

DATASET_ADD_OUT = {"saved": True, "sample_id": "20261118_101530_posto-01_a1b2c3", "polygons": 4, "pending_samples": 12, "warnings": []}

ERROR_BODY = {"error": "INVALID_INPUT", "message": "model must be auto, s or x"}

# One example per error code (name, message)
ERRORS = {
    400: ("INVALID_INPUT", "model must be auto, s or x"),
    401: ("UNAUTHORIZED", "missing token (Authorization: Bearer <token>)"),
    403: ("UNAUTHORIZED", "this request belongs to another station"),
    409: ("MODEL_UNAVAILABLE", "model x is not available: estimated 6.9 s per photo, above the 5.5 s limit"),
    422: ("LIMITS_NOT_DETECTED", "the 4 table markers were not all found in the live image"),
    503: ("CAMERA_UNAVAILABLE", "no camera connected"),
    504: ("TIMEOUT", "the request took longer than 10 s"),
    500: ("INTERNAL_ERROR", "RuntimeError: unexpected fault"),
}

# Messages that fit ONE route better than the generic example above
ROUTE_ERRORS = {
    "detect": {400: ("INVALID_INPUT", "model must be auto, s or x"), 500: ("INTERNAL_ERROR", "RuntimeError: the record could not be written")},
    "camera_frame": {503: ("CAMERA_UNAVAILABLE", "no camera connected")},
    "hazard_confirm": {400: ("INVALID_INPUT", "decision must be one of confirmed, confirmed_not_accessible, false_alarm")},
    "report": {400: ("INVALID_INPUT", "type must be one of lamp_not_detected, wrong_class, wrong_pose, other")},
    "display_complete": {400: ("INVALID_INPUT", "display_id is longer than 40 characters")},
    "station_ready": {400: ("INVALID_INPUT", "model.version is longer than 60 characters")},
    "station_model": {400: ("INVALID_INPUT", "the order is cancelled: no download expected"), 403: ("UNAUTHORIZED", "this order belongs to another station")},
    "station_result": {400: ("INVALID_INPUT", "the order is active: no result expected"), 403: ("UNAUTHORIZED", "this order belongs to another station")},
    "dataset_add": {400: ("INVALID_INPUT", "request_id is required: the /v1/detect request this sample comes from")},
}

H = "-H 'Authorization: Bearer $TOKEN'"
BASE = "http://localhost:8000"

CURL = {
    "health": f"curl {H} {BASE}/v1/health",
    "camera_frame": f"curl {H} -D - -o frame.jpg {BASE}/v1/camera/frame   # the header X-Hands-Present is true, false or unknown",
    "detect_upload_2d": f"curl {H} -F image=@photo.jpg -F model=auto -F conf=0.5 {BASE}/v1/detect",
    "detect_upload_3d": (f"curl {H} -F image=@color.png -F depth=@depth.png -F fx=615.6 -F fy=615.6 -F cx=320 -F cy=265 "
                         f"{BASE}/v1/detect   # depth: 16-bit PNG in mm, same size as the colour image"),
    "detect_camera": f"curl {H} -F source=camera -F model=auto {BASE}/v1/detect   # the API captures colour + depth itself",
    "hazard_confirm": (f"curl {H} -H 'Content-Type: application/json' "
                       f"-d '{{\"request_id\": \"a1b2c3d4e5f6\", \"decision\": \"confirmed\"}}' {BASE}/v1/hazard/confirm"),
    "report": (f"curl {H} -H 'Content-Type: application/json' "
               f"-d '{{\"request_id\": \"a1b2c3d4e5f6\", \"type\": \"wrong_class\", \"note\": \"cable marked as connector\"}}' {BASE}/v1/report"),
    "display_complete": (f"curl {H} -H 'Content-Type: application/json' -d '{{}}' {BASE}/v1/display/complete   # the operator finished one display: its saved photos are sent (also counted on the admin dashboard)"),
    "station_ready": (f"curl {H} -H 'Content-Type: application/json' -d '{{\"ready\": true, \"model\": {{\"name\": \"yolo26s-seg\", \"version\": \"v3-D1w\"}}, \"free_mb\": 20480}}' {BASE}/v1/station/ready   # every 30 s; the answer carries the pending model order, only when ready is true"),
    "station_model": f"curl {H} -o model.pt {BASE}/v1/station/command/4/model   # download of the model of an order; check the SHA-256 of the order before loading it",
    "station_result": (f"curl {H} -H 'Content-Type: application/json' -d '{{\"status\": \"active\"}}' {BASE}/v1/station/command/4/result   # downloading, active or failed (with detail)"),
    "dataset_add": (f"curl {H} -F image=@photo.jpg "
                    f"-F 'labels=[{{\"class\": \"main_board\", \"polygon\": [[412, 230], [480, 232], [478, 300], [410, 298]]}}]' "
                    f"-F request_id=a1b2c3d4e5f6 {BASE}/v1/dataset/add"),
}


def code_samples(*keys):   # OpenAPI vendor extension x-codeSamples (shown by Redoc and similar viewers)
    return {"x-codeSamples": [{"lang": "Shell", "label": "curl", "source": CURL[k].split("   #")[0]} for k in keys]}
