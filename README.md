# FPD Component Detection

Repository for the Applied Data Science for Engineering project on detecting components of flat-panel displays (FPDs) for robotic disassembly.

> **Project status:** This repository currently contains the B3 folder structure. Architecture and technical details are design targets, not claims of implemented functionality. Check with the team before submission.

## Planned processing flow

1. Capture: Intel RealSense colour + depth or uploaded photo.
2. Pre-processing: ROI crop and CPL filter as applicable.
3. Model selection: hardware-based small (`s`) or large (`x`) model selection with a 5.5 s target.
4. Inference: YOLO26 segmentation, 21 planned component classes.
5. Post-processing: masks + depth to estimate 3D centroid and PCA orientation.
6. Output: robot-ready component list with estimated 3D pose and mercury-lamp hazard alert.

Planned review loop: operator review → engineer corrections → add to dataset → weekly retraining → updated model weights.

Future work: robot hand-eye calibration; table detection (ArUco or depth plane); central GPU server.

## Folder structure

```text
src/
  inference/        # Inference, pre-processing, model selection
  3d/               # Depth to 3D / pose estimation
  app/              # Operator review and results
benchmark/          # Inference and performance tests
scripts/
  training/         # Training scripts
  evaluation/       # Evaluation scripts
docs/
  diagram/          # B1 architecture diagram
  api/              # B5 OpenAPI YAML aligned to A1 design decisions
  report/           # B2 component descriptions and report
data/               # Links/descriptions only; no photographs
```

## Next steps

- Place the final B1 diagram in `docs/diagram/`.
- Place the reviewed B2 descriptions in `docs/report/`.
- Review the [A1-aligned B5 OpenAPI YAML](docs/api/openapi.yaml) with Person A; confirm the remaining proposed transport and authentication details.
- Record approved external dataset sources in `data/README.md`.
- Invite all three members with write access.
- Confirm the [proposed AGPL-3.0 licence](LICENSE-STATUS.md) with supervisors before adding a final root `LICENSE`.

**Important:** Do not upload photos, original datasets, `.pt` weights, `runs/`, `folds/` or `dataset_log/` to the repository.

## Assignment deliverables and status

- **B1:** [System Architecture diagram and editable Canva](docs/diagram/B1_System_Architecture.md) (drafted, confirm actual implementation).
- **B2:** [Component descriptions](docs/report/B2_Component_Descriptions.md) (drafted, confirm details with Ângelo).
- **B3:** Folder structure created; team write access still to be confirmed.
- **B4:** [Gitignore](.gitignore) implemented; [AGPL-3.0 proposed licence](LICENSE-STATUS.md) awaiting supervisor approval.
- **B5:** [A1-aligned OpenAPI YAML](docs/api/openapi.yaml) is in place; request encoding, token transport and other items are still proposals, and implementation has not been verified.

## B1 and B2 deliverables

- **B1 architecture diagram:** [GitHub diagram and Canva source](docs/diagram/B1_System_Architecture.md).
- **B2 component descriptions:** [Complete GitHub-readable text](docs/report/B2_Component_Descriptions.md).

The B1 original is maintained as an editable Canva design; the B2 source was supplied as a Word document and its text is transcribed into Markdown for easy reviewing in GitHub. Confirm implementation details with Ângelo.
