# System Architecture Diagram

The flowcharts below present the detection pipeline, the human review loop and the planned system integrations.

## Main workflow

```mermaid
flowchart LR
    A["1. Capture<br/>RealSense colour + depth<br/>or uploaded photo"] --> B["2. Pre-processing<br/>ROI crop + CPL filter"]
    B --> C["3. Model selection<br/>Read PC hardware<br/>small (s) / large (x)<br/>≤ 5.5 s target"]
    C --> D["4. Inference<br/>YOLO26 segmentation<br/>21 classes"]
    D --> E["5. Post-processing<br/>Masks to 3D<br/>depth centroid + PCA"]
    E --> F["6. Output<br/>Component list + 3D pose<br/>⚠ Mercury lamp alert"]
```

## Human-in-the-loop improvement

```mermaid
flowchart LR
    A["Output"] --> B["Review interface<br/>Engineer corrections"]
    B --> C["Add to dataset"]
    C --> D["Retraining on the central server"]
    D --> E["New weights"]
    E --> F["Inference model"]
```

## Central server

Administration site, sample review, training on its GPU and model distribution. Inference runs on each station.

## Work area

Optional: ArUco table markers or a fixed rectangle (not validated on a real work station).

## Planned future integration

- **Hand-eye calibration:** Align robot and camera coordinate systems.

**Legend:** The diagram separates the core processing pipeline from later integration stages.
