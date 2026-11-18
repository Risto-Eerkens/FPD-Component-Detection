# B5. OpenAPI specification

The OpenAPI document defines the HTTP interface for our FPD component detection service. It provides consistent request and response formats for the desktop application, detection pipeline and external robot clients.

**Specification:** [openapi.yaml](openapi.yaml)  
**Format:** OpenAPI 3.1  
**Service:** FastAPI, accessible from the local station or the central server

## API endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/v1/health` | Camera connectivity, input modes, hardware and model availability |
| POST | `/v1/detect` | Component segmentation, hazard information and optional 3D pose estimation |
| POST | `/v1/hazard/confirm` | Record an operator's decision about a hazard warning |

## Detection workflow

The detection endpoint supports 2D image uploads, aligned colour/depth uploads and, in a subsequent integration stage, direct camera capture. Uploaded depth is represented as a 16-bit PNG in millimetres, with matching camera intrinsics. The service supports automatic model selection as well as explicit selection of the small or large segmentation model.

Each result contains a request identifier, timestamp, station identifier, input mode, model name and version, processing times, detected objects, warnings and hazard information. Objects include class, confidence, review flag and a polygon in image pixel coordinates. A reliable depth-based pose includes centroid, PCA axes, size, valid depth points and a quality indicator, all in the camera coordinate frame. The pose field is omitted for 2D results.

## Safety and operator review

Hazard detection uses a separate confidence threshold of 0.10 for `backlight_strip` and `led_strip`, independent of the general detection threshold of 0.5. Detections with confidence below the configurable 0.6 review threshold are flagged for review.

The controller holds the safety-stop state. The detection API does not command the robot. A hazard warning requires operator handling, and a failed request, timeout, missing hazard field or unavailable API must be handled as unsafe. The confirmation endpoint records one of three decisions: `confirmed`, `confirmed_not_accessible`, or `false_alarm`.

## Integration and configuration

- Multipart requests carry source, model, confidence, image, depth and camera intrinsics.
- Each station uses a bearer token; the administration interface has separate credentials.
- `classes.yaml` maintains component class names and IDs.
- `config.yaml` holds thresholds and runtime settings.
- Trace logging associates decisions and model versions with request IDs.
- Corrections, problem reports, dataset synchronisation and CVAT validation are separate workflow components.

The interface can be extended as the camera module, hand-detection gate, robot calibration and central-server workflow are integrated. Schema changes can be introduced under a new API version without breaking existing clients.

Related documentation: [B1 system architecture](../diagram/System_Architecture.md), [B2 component descriptions](../report/B2_Component_Descriptions.md).
