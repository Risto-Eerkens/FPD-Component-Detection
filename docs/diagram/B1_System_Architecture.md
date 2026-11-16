# B1. System Architecture Diagram

**Original Canva design:** [FPD Recycling – System Architecture (Exact To-Do)](https://www.canva.com/d/2bCQI6ObylPIsVU)

**Editable Canva link:** [Open the design in Canva](https://www.canva.com/d/YOPbnFoaD1xf8Wy)

This is the team's previously prepared **one-page architecture diagram**, with English labels and a **Done / Future** legend. The diagram itself remains hosted in Canva, not exported into this repository. The flowchart below is a text-based companion to make the structure viewable in GitHub.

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

**Legend:** The Canva figure distinguishes existing/targeted pipeline content from future extensions. Actual implementation status of B1 core components must be confirmed with the team.

> **Note:** The Canva drawing is the authoritative visual for B1. This Markdown flowchart is provided to make the repository understandable without opening Canva.
