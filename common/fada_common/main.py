"""FastAPI app. Run: python server/run.py   (docs page: http://127.0.0.1:8000/docs). Decisions: API_design_decisions_A1 (D3, D8, D16, D17, D18, D25)."""
import asyncio
import contextlib
import io
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, UploadFile, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, HTMLResponse, Response
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi.security import HTTPAuthorizationCredentials
from fada_common.cpu_speed import no_hands_s
from fada_common.sample_link import install_receiver
from fada_common.station_events import install_events
from fada_common.station_link import install_link
from fada_common import errors
from fada_common.auth import station_dependency, bearer
from fada_common.dataset import DatasetStore
from fada_common.station_sync import install_station_sync
from fada_common.examples import ERRORS, ROUTE_ERRORS, code_samples
from fada_common.schemas import DatasetAddOut, DetectResponse, DisplayCompleteIn, DisplayCompleteOut, ErrorBody, HazardConfirmIn, HazardConfirmOut, Health, ReportIn, ReportOut
from fada_common.trace import DECISIONS, REPORT_TYPES, TraceStore
from fada_common.settings import load_settings
from fada_common.core.ply import cloud_to_depth
from fada_common.core.pose import box_on_plane, object_pose, rasterize
from fada_common.core.camera import CameraError, make_camera, validate_frame
from fada_common.core.hands import make_hands
from fada_common.core.roi import WorkArea, inside_area, prepare_with_area

MAX_IMAGE_BYTES = 25 * 1024 * 1024
NAMES = {400: "INVALID_INPUT", 401: "UNAUTHORIZED", 403: "UNAUTHORIZED (the request_id belongs to another station)", 409: "MODEL_UNAVAILABLE", 422: "LIMITS_NOT_DETECTED",
         503: "CAMERA_UNAVAILABLE", 504: "TIMEOUT", 500: "INTERNAL_ERROR"}   # an unknown route or method answers 400 INVALID_INPUT: there is no 404


def errs(route, *codes):   # only the errors a route can really answer, for the OpenAPI file
    ex = lambda c: ROUTE_ERRORS.get(route, {}).get(c, ERRORS[c])
    return {c: {"model": ErrorBody, "description": NAMES[c],
                "content": {"application/json": {"example": {"error": ex(c)[0], "message": ex(c)[1]}}}} for c in codes}


def create_app(settings=None, detector=None, timeout_s=None, camera=None, hands=None, extend=None, operator_page=None):
    """extend(app, settings): called at the end, so the central server can add its admin pages"""
    settings = settings or load_settings()
    if not (settings.admin or {}).get("enabled"):   # a station: the models received from the central server replace those of config.yaml
        from fada_common.model_update import apply_saved_models
        settings = apply_saved_models(settings)
    if detector is None:
        from fada_common.core.detector import Detector   # loads the models and warms them up before the first request is accepted
        detector = Detector(settings, require_model=False)   # no weights: the station starts anyway and the operator loads them in Settings > Models
    camera = camera or make_camera(settings.camera)
    hands = hands or make_hands(settings.hands, settings.device)
    timeout = timeout_s or settings.limits.request_timeout_s
    lock = threading.Lock()   # one inference at a time
    trace = TraceStore(settings.data_dir, settings.limits.retention_days)
    dataset = DatasetStore(settings.data_dir / "dataset_log", settings.classes, settings.classes_version)

    @contextlib.asynccontextmanager
    async def lifespan(_):
        async def purge_loop():   # D21: raw images older than the retention period are deleted
            while True:
                await run_in_threadpool(trace.purge_expired)
                await asyncio.sleep(6 * 3600)
        async def retime_loop():   # a model blocked as too slow at start-up may fit later
            while True:
                await asyncio.sleep(settings.limits.retime_s)
                blocked = getattr(detector, "blocked", None)
                if not blocked or time.monotonic() - detector.last_used < settings.limits.retime_idle_s:
                    continue
                for size in list(blocked):
                    got = lock.acquire(blocking=False)
                    if not got:
                        break   # a request is running
                    try:
                        await run_in_threadpool(detector.retime, size)
                    finally:
                        lock.release()
        task = asyncio.create_task(purge_loop())
        task2 = asyncio.create_task(retime_loop())
        yield
        task.cancel(); task2.cancel()
        camera.close()

    app = FastAPI(title="FPD detection API", version="v1", lifespan=lifespan,
                  description="Detections for flat panel display parts. It never commands the robot. Any error means NOT SAFE: the arm does not act.")
    errors.install(app)
    if not (settings.admin or {}).get("enabled"):   # a station
        from fada_common.central_link import install_token_forward
        install_token_forward(app, settings)

    def clean_openapi():   # FastAPI adds a default 422 to every route with inputs
        if app.openapi_schema is None:
            schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
            for path in schema["paths"].values():
                for op in path.values():
                    if "HTTPValidationError" in str(op["responses"].get("422")):   # keep the real 422 (LIMITS_NOT_DETECTED, /v1/detect)
                        op["responses"].pop("422")
            for name in ("HTTPValidationError", "ValidationError"):
                schema.get("components", {}).get("schemas", {}).pop(name, None)
            app.openapi_schema = schema
        return app.openapi_schema
    app.openapi = clean_openapi
    station = station_dependency(settings.stations_file)
    uploader = None
    install_station_sync(app, settings, station, errs, ErrorBody)   # model distribution: /v1/station/ready, /v1/station/command/{id}/model and /result
    from fada_common.core.detector import ModelUnavailable

    @app.get("/test", response_class=HTMLResponse, include_in_schema=False)
    def test_page():   # development page (step 7): a plain HTML file that only calls /v1/
        return HTMLResponse((Path(__file__).parent / "static" / "test.html").read_text(encoding="utf-8"))

    @app.get("/v1/station/whoami", include_in_schema=False)
    def station_whoami(station_id: str = Depends(station)):   # used by a station that was given a token by this
        from fada_common.station_files import drop_codes
        drop_codes(settings.stations_file, station_id)   # the token was pasted: a token file made for it stops working
        return {"station_id": station_id}

    @app.get("/app", response_class=HTMLResponse, include_in_schema=False)
    def operator_app():
        if operator_page is None:
            raise errors.ApiError("INVALID_INPUT", "this server has no operator screen (it belongs to the client)")   # the operator screen (left rail, touch and mouse): the page the desktop window shows
        return HTMLResponse(Path(operator_page).read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})

    @app.get("/test/logo.png", include_in_schema=False)
    def test_logo():   # the INESC TEC logo of the test page
        logo = Path(__file__).resolve().parent / "images" / "INESCTEC_logotipo_color.png"
        if not logo.is_file():   # file missing: the page hides the logo
            return Response(status_code=404)
        return FileResponse(logo, media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.get("/test/trace/{request_id}/{kind}", include_in_schema=False)
    def test_trace_file(request_id: str, kind: str, station_id: str = Depends(station)):   # for the test page only: the image / depth the server captured itself (source=camera)
        row = _own_request(request_id, station_id)
        rel = row["image_path"] if kind == "image" else row["depth_path"] if kind == "depth" else None
        f = trace.dir / rel if rel else None
        if f is None or not f.exists():
            raise errors.ApiError("INVALID_INPUT", f"no {kind} stored for this request (kind: image or depth; raw images are purged after the retention period)")
        return FileResponse(f)

    @app.get("/live", response_class=HTMLResponse, include_in_schema=False)
    def live_page():   # webcam demo page: calls POST /v1/detect frame by frame
        return HTMLResponse((Path(__file__).parent / "static" / "live.html").read_text(encoding="utf-8"))

    @app.get("/v1/health", response_model=Health, responses=errs("health", 401, 500), tags=["status"], openapi_extra=code_samples("health"))
    def health(_: str = Depends(station)):
        h = detector.health()
        present, reason = camera.status()
        return {"status": "ok", "api_version": "v1", "modes": ["upload_2d", "upload_3d"] + ([m for m in ("camera_2d", "camera_3d") if m in camera.modes] if present else []),
                "camera": {"present": present, "type": camera.name, "reason": reason, "hands_detector": hands.available, "auto_capture": {**(settings.auto_capture or {}), "hand_check_s": hands_every, "no_hands_s": no_hands_s(settings.auto_capture, hands_every)}},
                "hardware": h["hardware"], "models": h["models"], "warnings": h["warnings"] + (["cpu_too_slow"] if (settings.hands or {}).get("cpu_too_slow") else [])}

    hands_every = float((settings.hands or {}).get("live_interval_s", 0.5))   # config.yaml hands.live_interval_s (0 = every frame)
    hands_last = {"at": float("-inf"), "value": None}

    @app.get("/v1/camera/frame", response_class=Response, responses={200: {"description": "one JPEG of the live view", "content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}},
                                   "headers": {"X-Hands-Present": {"description": "true / false: a hand is / is not in the work area; unknown: no hand detector (D24, privacy layer, not a safety function)", "schema": {"type": "string", "enum": ["true", "false", "unknown"]}}}}, **errs("camera_frame", 401, 503, 500)}, tags=["camera"], openapi_extra=code_samples("camera_frame"))
    async def camera_frame(station_id: str = Depends(station), hands_every_s: float = Query(None, ge=0, le=5, alias="hands_every_s", description="optional: run the hand detector at most every this many seconds for this request (0 = every frame); default hands.live_interval_s of config.yaml")):
        """One frame of the camera for the operator's live view (colour only, no detection, nothing is stored). The client asks again and again (a few times
        per second). The header X-Hands-Present (true, false or unknown) says whether a hand is in the work area (D24, privacy layer, not a safety function); the client counts the time. The photo that is analysed is taken by POST /v1/detect with source=camera."""
        try:
            img = await run_in_threadpool(camera.preview)
        except CameraError as e:
            raise errors.ApiError("CAMERA_UNAVAILABLE", str(e))
        buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=75)
        now = time.monotonic()   # D24: hands in the work area? (None = no hand detector)
        if now - hands_last["at"] >= (hands_every if hands_every_s is None else hands_every_s):
            hands_last["value"] = await run_in_threadpool(hands.present, img, settings.work_area)
            hands_last["at"] = time.monotonic()
        h = hands_last["value"]
        return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Hands-Present": "unknown" if h is None else str(h).lower()})

    @app.post("/v1/detect", response_model=DetectResponse, response_model_exclude_none=True, responses=errs("detect", 400, 401, 409, 422, 503, 504, 500), tags=["detection"],
              openapi_extra=code_samples("detect_upload_2d", "detect_upload_3d", "detect_camera"))
    async def detect(image: UploadFile = File(None, description="colour photo (jpeg or png)"),
                     model: str = Form("auto", description="auto, s or x"),
                     conf: float = Form(None, description=f"general threshold, default {settings.thresholds.detect_conf_default}; lamps use the fixed hazard threshold"),
                     source: str = Form("upload", description="upload (default), or camera: the API captures a colour + depth pair itself (no image or depth in the request)"),
                     depth: UploadFile = File(None, description="optional (3D mode): a 16-bit PNG in millimetres (0 = no measurement) aligned to the colour image and of the same size, OR a RealSense Viewer .ply (converted here, warning ply_converted)"),
                     fx: float = Form(None, description="focal length x in pixels (with depth; optional for 640x480 and 1280x720: defaults of our captures, warning default_intrinsics)"),
                     fy: float = Form(None, description="focal length y in pixels (required with depth)"),
                     cx: float = Form(None, description="optical centre x in pixels (required with depth)"),
                     cy: float = Form(None, description="optical centre y in pixels (required with depth)"),
                     station_id: str = Depends(station)):
        t0 = time.perf_counter()
        live = source == "camera"
        if source not in ("upload", "camera"):
            raise errors.ApiError("INVALID_INPUT", "source must be upload or camera")
        if model not in ("auto", "s", "x"):
            raise errors.ApiError("INVALID_INPUT", "model must be auto, s or x")
        if conf is not None and not 0 < conf <= 1:
            raise errors.ApiError("INVALID_INPUT", "conf must be in (0, 1]")
        if live and (image is not None or depth is not None):
            raise errors.ApiError("INVALID_INPUT", "source=camera captures its own image: do not send image or depth")
        if not live and image is None:
            raise errors.ApiError("INVALID_INPUT", "image is required")
        depth_m, used_default, ply_raw, K, depth_bytes = None, False, None, (fx, fy, cx, cy), None
        if live:
            try:
                frame = validate_frame(await run_in_threadpool(camera.capture))   # a faulty adapter is refused here, not given to the model
            except CameraError as e:
                raise errors.ApiError("CAMERA_UNAVAILABLE", str(e))
            img, K = frame.color, frame.K
            buf = io.BytesIO(); img.save(buf, "PNG"); data = buf.getvalue()   # the trace keeps what the model was given
            if frame.depth_mm is not None:
                depth_m = frame.depth_mm.astype(np.float64) / 1000.0
                buf = io.BytesIO(); Image.fromarray(frame.depth_mm.astype(np.uint16)).save(buf, "PNG"); depth_bytes = buf.getvalue()
        else:
            data = await image.read()
            if not data or len(data) > MAX_IMAGE_BYTES:
                raise errors.ApiError("INVALID_INPUT", "empty image or larger than 25 MB")
            try:
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError):
                raise errors.ApiError("INVALID_INPUT", "the file is not a readable image")
            if depth is not None:
                raw = depth_bytes = await depth.read()
                if raw[:3] == b"ply":
                    ply_raw = raw   # a RealSense Viewer point cloud: converted to a depth map inside run()
                else:
                    if all(v is None for v in K) and (img.width, img.height) in settings.camera_defaults:
                        K = settings.camera_defaults[(img.width, img.height)]   # upload mode only
                        used_default = True
                    if None in K or K[0] <= 0 or K[1] <= 0:
                        raise errors.ApiError("INVALID_INPUT", f"depth needs fx, fy, cx, cy (pixels, fx and fy above 0); there is no default for {img.width}x{img.height}")
                    try:
                        dimg = Image.open(io.BytesIO(raw))
                        if dimg.mode not in ("I;16", "I"):
                            raise ValueError
                        depth_m = np.asarray(dimg, dtype=np.float64) / 1000.0
                    except (UnidentifiedImageError, OSError, ValueError):
                        raise errors.ApiError("INVALID_INPUT", "depth must be a 16-bit grayscale PNG in millimetres (or a RealSense Viewer .ply)")
                    if depth_m.shape != (img.height, img.width):
                        raise errors.ApiError("INVALID_INPUT", f"depth is {depth_m.shape[1]}x{depth_m.shape[0]} and the image {img.width}x{img.height}: they must have the same size")


        extra_warnings = []

        def run():
            nonlocal depth_m, K
            with lock:
                masked, (ox, oy), area, area_poly = prepare_with_area(img, settings.work_area)   # crop to the work area, white outside it (as in V3 training)
                if area == "not_found" and live:   # D15: the live camera needs the table markers
                    raise errors.ApiError("LIMITS_NOT_DETECTED", "the four table markers were not all found in the camera image")
                if area == "not_found":   # upload modes work without the markers (D15)
                    extra_warnings.append("work_area_not_found")
                res = detector.detect(masked, model, conf)
                if ox or oy:   # polygons back to pixels of the image that was sent, so depth and pose stay aligned
                    for o in res["objects"]:
                        o["polygon"] = [[x + ox, y + oy] for x, y in o["polygon"]]
                        if "box" in o:
                            o["box"] = [[x + ox, y + oy] for x, y in o["box"]]
                if area_poly is not None:   # only objects inside the work area count; a hazard is never dropped (fail safe)
                    keep = [o for o in res["objects"] if o["class"] in settings.hazard_classes or inside_area(o["polygon"], area_poly)]
                    if len(keep) < len(res["objects"]):
                        extra_warnings.append("objects_outside_work_area_removed")
                        res["objects"] = keep
                t1 = time.perf_counter()
                if ply_raw is not None:
                    try:
                        d_mm, K, qc = cloud_to_depth(ply_raw, img)
                    except ValueError as e:
                        raise errors.ApiError("INVALID_INPUT", f"depth .ply: {e}")
                    if qc > settings.ply.max_fit_error:   # the colours of the cloud and the photo do not match
                        dflt = settings.camera_defaults.get((img.width, img.height))
                        if dflt is None:
                            raise errors.ApiError("INVALID_INPUT", f"could not align the point cloud with the photo (colour error {qc:.0f}) and there is no default for {img.width}x{img.height}")
                        d_mm, K, _ = cloud_to_depth(ply_raw, img, fixed=(dflt[0], dflt[2], dflt[3], 0.011, 0.021))
                        extra_warnings.append("ply_fit_failed_defaults")
                    elif qc > settings.ply.poor_fit_error:
                        extra_warnings.append("ply_fit_poor")
                    extra_warnings.append("ply_converted")
                    depth_m = d_mm.astype(np.float64) / 1000.0
                if depth_m is not None:
                    for o in res["objects"]:
                        o["pose"] = object_pose(rasterize(o["polygon"], img.height, img.width), depth_m, K[0], K[1], K[2], K[3], settings.pose)
                        if "box" in o:
                            o["box_m"] = box_on_plane(o["box"], o["pose"], K[0], K[1], K[2], K[3])
                    res["timing_ms"]["pose"] = round((time.perf_counter() - t1) * 1000, 1)
                return res
        try:
            out = await asyncio.wait_for(run_in_threadpool(run), timeout)
        except asyncio.TimeoutError:   # the worker thread cannot be stopped
            raise errors.ApiError("TIMEOUT", f"detection took longer than {timeout:g} s")
        except ModelUnavailable as e:
            raise errors.ApiError("MODEL_UNAVAILABLE", str(e))
        out["warnings"] += extra_warnings
        if used_default:
            out["warnings"].append("default_intrinsics")
        out["timing_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 1)
        resp = {"request_id": uuid.uuid4().hex[:12], "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "station_id": station_id, "mode": ("camera_" if live else "upload_") + ("3d" if depth_m is not None else "2d"), **out}
        try:
            await run_in_threadpool(trace.record_request, resp, data, depth_bytes)
        except Exception as e:
            raise errors.ApiError("INTERNAL_ERROR", f"could not write the trace record ({type(e).__name__}): no answer is given")
        return resp

    def _own_request(request_id, station_id):
        row = trace.get_request(request_id)
        if row is None:
            raise errors.ApiError("INVALID_INPUT", f"unknown request_id {request_id}")
        if row["station_id"] != station_id:
            raise errors.ApiError("UNAUTHORIZED", "this request belongs to another station", status=403)
        return row

    @app.post("/v1/hazard/confirm", response_model=HazardConfirmOut, responses=errs("hazard_confirm", 400, 401, 403, 500), tags=["hazard"], openapi_extra=code_samples("hazard_confirm"))
    async def hazard_confirm(body: HazardConfirmIn, station_id: str = Depends(station)):
        """Records the operator's answer to a hazard alert (D26). The API holds no state: the client or the robot controller decides what to do."""
        if body.decision not in DECISIONS:
            raise errors.ApiError("INVALID_INPUT", f"decision must be one of {', '.join(DECISIONS)}")
        _own_request(body.request_id, station_id)
        return {"recorded": True, "decision_id": await run_in_threadpool(trace.record_decision, body.request_id, station_id, body.decision, body.note)}

    @app.post("/v1/report", response_model=ReportOut, responses=errs("report", 400, 401, 403, 500), tags=["hazard"], openapi_extra=code_samples("report"))
    async def report(body: ReportIn, station_id: str = Depends(station)):
        """'Report a problem' (D22): the image and the response go to the review queue, outside the short retention period."""
        if body.type not in REPORT_TYPES:
            raise errors.ApiError("INVALID_INPUT", f"type must be one of {', '.join(REPORT_TYPES)}")
        _own_request(body.request_id, station_id)
        rid, notify = await run_in_threadpool(trace.record_report, body.request_id, station_id, body.type, body.note)
        return {"recorded": True, "report_id": rid, "engineer_notified": notify}

    @app.post("/v1/display/complete", response_model=DisplayCompleteOut, responses=errs("display_complete", 400, 401, 500), tags=["display"], openapi_extra=code_samples("display_complete"))
    async def display_complete(body: DisplayCompleteIn = None, station_id: str = Depends(station)):
        """The operator finished disassembling ONE display. Stored as a station event (time + station, display label) for the productivity chart of the admin dashboard.
        The photos saved with /v1/dataset/add since the last call become one group: only then are they sent, and the central server gives the group its display number.
        No image and no operator identity (D11: station level indicators, no ranking of workers)."""
        group = await run_in_threadpool(dataset.close_group, station_id)
        eid, ts = await run_in_threadpool(trace.record_display, station_id, (body.display_id if body else None) or group)
        return {"recorded": True, "event_id": eid, "timestamp": ts}

    @app.post("/v1/dataset/add", response_model=DatasetAddOut, responses=errs("dataset_add", 400, 401, 403, 500), tags=["dataset"], openapi_extra=code_samples("dataset_add"))
    async def dataset_add(image: UploadFile = File(None, description="the ORIGINAL photo (jpeg or png), stored unchanged"),
                          labels: str = Form("[]", description='JSON list [{"class": "main_board", "polygon": [[x, y], ...]}] in pixels of the photo, as corrected by the operator; [] saves a photo without objects'),
                          request_id: str = Form(None, description="REQUIRED: the /v1/detect request this sample comes from (must be this station's); model, version and hazard decision are taken from it"),
                          depth: UploadFile = File(None, description="optional 16-bit PNG in mm, same size as the photo (no PLY)"),
                          station_id: str = Depends(station), cred: HTTPAuthorizationCredentials = Depends(bearer)):
        """'Add to dataset' (D9): saves photo + YOLO labels + a metadata.csv row as PENDING for the engineer's review. It does not train anything.
        The photo has no display number yet: POST /v1/display/complete closes the display, then the central server gives it one."""
        if image is None:
            raise errors.ApiError("INVALID_INPUT", "image is required")
        data = await image.read()
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise errors.ApiError("INVALID_INPUT", "empty image or larger than 25 MB")
        if not request_id:
            raise errors.ApiError("INVALID_INPUT", "request_id is required: the /v1/detect request this sample comes from")
        row = _own_request(request_id, station_id)
        hands_check = "not_checked"   # privacy filter (D23): a photo with a hand never enters the dataset
        try:
            whole = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            whole = None   # DatasetStore.add answers 400 "not a readable image"
        if whole is not None:
            found = await run_in_threadpool(hands.present, whole, WorkArea())   # the WHOLE photo, not only the work area
            if found:
                raise errors.ApiError("INVALID_INPUT", "a hand was detected in the photo: it was NOT saved. Take the photo again without hands or people")
            hands_check = "no_hands" if found is False else "not_checked"
        depth_bytes = await depth.read() if depth is not None else None
        decision = await run_in_threadpool(trace.last_decision, request_id)
        out = await run_in_threadpool(dataset.add, station_id, data, labels, request_id, depth_bytes, row["model_size"], row["model_version"], decision, hands_check)
        if uploader and cred is not None:   # a station
            uploader.see(cred.credentials)
            out.update(server="waiting", server_message="it is sent when the display is finished")
        return out

    if (settings.admin or {}).get("enabled"):   # the central server takes the samples of the stations
        install_receiver(app, dataset, station)
        from fada_common.station_files import install_activation
        install_activation(app, settings)
        install_events(app, trace, station)
    else:   # a station: its link to the central server (alive signal, records, photos for review)
        uploader = install_link(app, settings, dataset, station, detector, lock)

    if extend:
        extend(app, settings)
    return app
