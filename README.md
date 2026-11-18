# FPD Component Detection

This repository contains the architecture, API specification and project structure for our Applied Data Science for Engineering project on detecting components in flat-panel displays (FPDs) for robotic disassembly.

## System overview

The detection pipeline processes an image of an FPD and returns information that can be used for component recognition, manual review and robot planning:

1. **Capture:** Intel RealSense colour/depth input or an uploaded image.
2. **Pre-processing:** Region-of-interest selection and reflection reduction using a CPL filter.
3. **Model selection:** Automatic selection of the small or large YOLO26 model based on hardware performance.
4. **Inference:** Segmentation of the project's 21 component classes.
5. **Post-processing:** Estimation of 3D centroids and principal axes using segmentation masks and depth.
6. **Output:** Component list, confidence values, available 3D poses and hazard warnings.

The operator workflow includes reviewing predictions, correcting annotations and collecting validated examples for later retraining. The service is designed to keep robot control separate from AI inference and to stop safely whenever detection information is missing or a potential hazard requires review.

## Repository structure

```text
src/
  inference/      # Image processing and model inference
  3d/             # Depth processing and pose estimation
  app/            # Application and operator interface
benchmark/        # Model runtime and performance comparisons
scripts/
  training/       # Training utilities
  evaluation/     # Evaluation utilities
docs/
  diagram/        # System architecture (B1)
  api/            # OpenAPI specification (B5)
  report/         # Component descriptions (B2)
  licensing/      # Licensing reference material
data/             # Dataset information and links only
```

The repository also includes a `.gitignore` to keep training artifacts, model weights, raw image data and generated logs out of version control.

## Project documentation

| Section | Document |
| --- | --- |
| B1: Architecture diagram | [System architecture](docs/diagram/System_Architecture.md) |
| B2: Component descriptions | [Architecture components](docs/report/B2_Component_Descriptions.md) |
| B3: Repository organisation | Folder structure shown above |
| B4: Licence and repository exclusions | [Licence information](LICENSE-STATUS.md) and [.gitignore](.gitignore) |
| B5: API specification | [OpenAPI YAML](docs/api/openapi.yaml) and [API documentation](docs/api/README.md) |

The B1 diagram is available as an editable Canva design. The B2 descriptions are also maintained in GitHub so they can be reused in the technical report.

## Development roadmap

The initial API integration focuses on 2D/3D image uploads, component detection, pose output, hazard reporting and traceability. Further stages connect the live camera, table-marker checks, hand-detection gate, annotation review, central model training and model distribution.

This repository provides the project structure and interface documentation. Application modules, model integration and end-to-end tests are added as the system is developed.

**Data management:** Raw photographs, original datasets, `.pt` weights, `runs/`, `folds/` and `dataset_log/` should not be committed to GitHub.
