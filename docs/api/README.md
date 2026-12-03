# API

FastAPI service of the station; the central server adds the station routes and the administration site. Specification: [openapi.yaml](openapi.yaml) (also [openapi.json](openapi.json)), generated from the code; do not edit it by hand. Request examples: [CURL_EXAMPLES.md](CURL_EXAMPLES.md).

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | camera, input modes, hardware, models |
| GET | `/v1/camera/frame` | one live-view image and whether hands are present |
| POST | `/v1/detect` | segmentation, hazard information, 3D pose when depth is available |
| POST | `/v1/hazard/confirm` | operator decision on a hazard alert: `confirmed`, `confirmed_not_accessible`, `false_alarm` |
| POST | `/v1/report` | report a problem |
| POST | `/v1/dataset/add` | save a reviewed sample |
| POST | `/v1/display/complete` | a display was finished |
| POST | `/v1/station/ready` | a station asks the server for work |
| GET | `/v1/station/command/{command_id}/model` | download a model |
| POST | `/v1/station/command/{command_id}/result` | report the result of a command |

## Safety rules
- Hazard classes (lamps) use a fixed confidence threshold of 0.10; detections default to 0.5, and those below 0.6 are flagged for review.
- The API never commands a robot. A hazard alert needs a decision of the operator; an error, a time-out, a missing hazard field or an unavailable API must be treated as not safe.
