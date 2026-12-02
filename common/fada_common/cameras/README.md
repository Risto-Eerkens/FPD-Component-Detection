# Adding a depth camera

The API talks to every camera through one small interface (`core/camera.py`, `CameraSource`, decision D5). The **Intel RealSense** is the default and the only camera
tested so far. Any other camera needs ONE file here, about 50 to 100 lines. You do not edit `core/` or `app/`.

## What the API needs from a camera (D4)
One aligned colour + depth pair per capture:

| | rule |
|---|---|
| colour | `PIL.Image`, mode **RGB** (many SDKs give BGR: convert) |
| depth | numpy **uint16**, shape `(height, width)` = the **same size as the colour image**, in **millimetres**, 0 = no measurement (many SDKs give metres as float, or raw depth units: convert; and **align the depth to the colour image**, every SDK has a function for it) |
| intrinsics `K` | `(fx, fy, cx, cy)` in pixels, of the **colour** image at that resolution |

The API checks every frame against these rules and answers `503 CAMERA_UNAVAILABLE` with the reason if the adapter breaks one: a faulty adapter can never feed the model or the robot.
A camera without depth (colour only) is allowed: the API then works in 2D (no pose, robot commands disabled, D3).

## Steps
1. Install the camera's Python SDK (for example `pip install pyorbbecsdk`, `depthai`, `pyzed`).
2. Copy `cameras/_template.py` to `cameras/<name>.py`, rename the class, fill in the three marked places: `status()`, `capture()`, `close()`.
   `cameras/example_synthetic.py` is a complete working example without hardware.
3. Run the checker with the camera plugged in, pointed at a table with parts:
   ```
   python common/tools/check_camera.py --module <name> --class <ClassName> --options '{"width": 1280, "height": 720}'
   ```
   It checks the points above (depth in millimetres, same size, alignment to the colour image by edge matching, plausible intrinsics, speed, stale frames), saves
   `camera_check/colour.png` and `camera_check/depth.png` (**look at them**: colour channel order cannot be detected by a program), and ends with a line for the D5 table.
   Add `--model "Camera name"` after a test on the real hardware; without it the line says "expected", not "tested".
4. Put it in `client/config.yaml`:
   ```yaml
   camera:
     type: custom
     module: <name>            # cameras/<name>.py (or the full path of a .py file)
     class: <ClassName>
     options: {width: 1280, height: 720}   # keyword arguments of __init__
   ```
5. Restart the API. `GET /v1/health` shows the camera (`type` = the `name` of your class), the test page (`/test`) shows the live view and the capture works as with the RealSense.

## Tips
- Open the camera in `capture()` the first time, not in `__init__`: the API must start even when the camera is unplugged. `status()` must be cheap (health calls it).
- Raise `CameraError("what happened")` when there is no frame. Reconnect inside the adapter if the SDK needs it.
- Optional `preview()` returns a colour image only (cheaper) for the operator's live view. Without it the API uses `capture().color`.
- The 3D pose is only as good as the depth: reflective screens and black parts are the hard case. A camera counts as **tested** for D5 only after the depth accuracy was measured on real displays in the lab (part of known height against the depth); until then it is **expected**.
- Without any adapter, the client can still capture with the SDK itself and send the pair to `POST /v1/detect` as an upload (colour + 16-bit PNG depth in mm + `fx fy cx cy`).
