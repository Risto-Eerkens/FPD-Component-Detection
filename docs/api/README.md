# B5. OpenAPI specification

- [Draft API specification (YAML)](openapi.yaml)
- **Status:** Technical proposal only; not yet the A1-defined interface.
- **Format:** OpenAPI 3.1.2 in YAML.

## Next action: confirm the A1 contract with Person A

The architecture and component descriptions are enough to draft possible
interfaces, but not enough to know the team's real endpoint contract. Confirm:

1. **Endpoints and methods:** exact routes, HTTP methods and expected status codes. Is an HTTP API required, or is the pipeline invoked locally?
2. **Image input:** file upload vs JSON/base64; accepted formats, maximum size, depth format, units and RealSense alignment.
3. **Inference output:** exact 21 class labels and IDs, segmentation mask encoding, confidence score and object IDs.
4. **3D data:** pose conventions, coordinate reference frame, depth unit (m/mm), centroid, PCA axis, and whether a full quaternion is returned.
5. **Runtime:** whether 5.5 seconds applies to model inference alone or the full process.
6. **Human-in-the-loop:** whether corrections and adding to the dataset are API endpoints or UI/internal code.
7. **Errors and security:** validation, error messages, authentication, service deployment and versioning.

Until A1 is available, the specification is a **draft**, not a confirmed
implementation or contract to submit as final. Weekly retraining, robot
calibration, table detection and a central GPU server are not represented
as working API routes because those behaviours are not confirmed.

Reference: [B1 diagram](../diagram/B1_System_Architecture.md) and
[B2 descriptions](../report/B2_Component_Descriptions.md).
