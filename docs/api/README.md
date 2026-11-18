# B5. OpenAPI specification

**Status:** Aligned to the decisions in **API design decisions (A1)** (updated 2026-11-14). This is a **design contract**, not proof that the API has been implemented, deployed or integration-tested.

**Specification:** [openapi.yaml](openapi.yaml) (OpenAPI 3.1).

## A1-defined routes

| Method | Route | Purpose | A1 |
| --- | --- | --- | --- |
| GET | `/v1/health` | Camera presence, available modes, hardware, model timings and availability | D3, D8, D25 |
| POST | `/v1/detect` | Synchronous FPD segmentation, optional camera-frame 3D pose, hazard field | D2-D4, D6-D8, D16-D18, D25 |
| POST | `/v1/hazard/confirm` | **Record only** the operator's decision; no robot commands | D7, D26 |

The former placeholder routes `/health`, `/v1/inference` and `/v1/reviews` were removed because they were not the named A1 API routes.

## Important rules encoded in B5

- **Inputs:** live RealSense camera (later phase), 2D upload, or aligned colour/depth upload. Uploaded depth is a 16-bit PNG in millimetres; 0 means missing depth. 3D uploads need camera intrinsics (D3-D5).
- **Model selection:** `model=auto|s|x`, `conf=0.5` default. Speed benchmark margin 1.25, model selection limit 5.5 s; the small model is never blocked (D8).
- **Hazards:** independent server-fixed confidence threshold **0.10** for `backlight_strip` and `led_strip`; response always has `hazard.present/classes/count/message` (D6-D7).
- **Review:** `review=true` for confidence **below 0.6**, a configurable starting value (D18).
- **Response:** `request_id`, `timestamp`, `station_id`, `mode`, model name/version/size, inference/pose/total timing in milliseconds, hazard, warnings and object list. Polygons use pixels of the **sent** image (D18).
- **Pose:** centroid, three PCA axes, size (metres), valid-depth-point count and quality, all in the camera frame (D2). In 2D mode, the `pose` property is **absent**.
- **Safety:** API and robot control are separate. A hazard, missing hazard field, timeout or error is **not safe**; the controller owns the stop state. Human validation is required between robot steps (D7, D14, D16, D26).
- **Errors:** fixed A1 names and HTTP mappings from D17: 400, 401/403, 409, 422, 503 and 504.
- **Station authentication:** one token per station, not individual worker login (D25).

## Deliberately marked as proposals or unresolved

A1 **does not** define the exact HTTP encoding of uploaded data, how the `model/conf/source` options are transported, the token's HTTP header, the full `/health` field names, the exact hazard-confirmation payload/receipt, or the upload-mode string values. B5 proposes multipart uploads, JSON camera intrinsics and a Bearer token, with these choices explicitly labelled in YAML. **Person A must confirm them before client implementation.**

The operator's **report a problem** button (D22), correction/add-to-dataset flow (D9), model distribution and CVAT integration do **not** have decided HTTP route names; B5 does not invent them. Camera capture, hand gate and ArUco checks are later-phase in the proposed D29 rollout. D27 hidden-lamp annotation and D28 train/validation split remain open.

## Before declaring B5 final

1. Ask Person A to confirm the proposed request encoding, source literals, authentication header and audit payload.
2. Obtain the actual `classes.yaml` mapping and reconcile names against the final model.
3. Compare actual FastAPI/Pydantic implementation with this schema; add implementation tests and validate `/openapi.json` when the service exists.
4. Agree separately on routes for operator corrections and reporting a problem if required for the MVP.
5. Confirm open A1 privacy/retention and licence questions with supervisors.

Related project documents: [B1 architecture](../diagram/System_Architecture.md), [B2 component descriptions](../report/B2_Component_Descriptions.md), and the A1 PDF supplied by the team.
