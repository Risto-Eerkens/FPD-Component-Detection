# System Architecture Diagram

**Canva design:** [FPD Recycling – System Architecture](https://www.canva.com/d/2bCQI6ObylPIsVU)

**Editable Canva link:** [Open the design in Canva](https://www.canva.com/d/YOPbnFoaD1xf8Wy)

The one-page architecture diagram presents the detection pipeline, human review loop and planned system integrations. The editable diagram is maintained in Canva. The flowcharts below provide a GitHub-readable overview of the main processing stages.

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
    C --> D["Weekly retraining"]
    D --> E["New weights"]
    E --> F["Inference model"]
```

## Planned future integrations

- **Hand-eye calibration:** Align robot and camera coordinate systems.
- **Table detection:** ArUco markers or a RealSense depth plane.
- **Central GPU server:** Shared inference compute.

**Legend:** The diagram separates the core processing pipeline from later integration stages.

> The Canva diagram and the GitHub flowcharts document the same system architecture.
