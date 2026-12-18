# From a planned route to a camera ribbon

At a fork, the plan tells us which exit to show. The camera tells us where its pavement begins. A useful test replays the same approach with two different plans and checks whether both ribbons reach the intended branches before the driver steers.

## RibbonNet today

```mermaid
flowchart TD
    frame["Front camera"] --> y["Frozen YOLOP"]
    frame -->|Grayscale| cnn["Visual CNN"]
    y -->|Road, paint, vehicles| cnn
    plan["GPS and active route"] --> routeGNN["RoadGraph with junction choices"]
    imu["Yaw rate, acceleration and speed"] --> gru["Motion GRU over 1.2 s"]
    cnn -->|24 per frame| head["Shared MLP per segment · 64 → 32 → 1"]
    routeGNN -->|24 per segment| head
    gru -->|16 per frame| head
    head --> angles["15 bounded heading corrections at 5 m intervals"]
    angles --> apply["Rotate the planned path"]
    plan --> apply
    apply --> draw["Project ribbon into video"]
    y -->|Vehicle mask| draw
```

[RibbonNet](ribbon_net.py) repeats the same image and motion features at every route segment. Only the graph features vary by segment. [The visual input](ribbon_vision.py) has four 54 × 96 channels. The paint mask cannot tell a white dash from a yellow line. The separate [bird’s-eye view (BEV) preview](README.md#experimental-birds-eye-views) uses inverse perspective mapping (IPM) and has no path into the current MLP.

## LaneFuse pilot

The [offline comparison](README.md#lanefuse-offline-comparison) tests a subset of the design below. Frozen UFLDv2 boundary curves, RGB, YOLOP road and paint evidence enter a sparse local ground view. A new RoadGraph, frozen Diffusion Planner route features and the existing frozen motion GRU form queries for gated attention. LaneFuse keeps RibbonNet's bounded angle output so both paths go through the same renderer. Typed markings, explicit lane connectivity and the probability grid remain proposals.

### Compare the navigation encoders

The [paired comparison](compare_nav_encoders.py) fits two versions of LaneFuse on the single-drive split recorded in the saved RibbonNet report. Set up the [LaneFuse assets and caches](README.md#lanefuse-offline-comparison) first. Pick an unused output directory.

```sh
.venv/bin/python -m nn.compare_nav_encoders --output captures/predictions/pretrained_fusion/nav
```

- **RoadGraph** learns one vector per segment from scratch, including maneuver and junction features. The input reserved for the planner vector stays zero.
- **Diffusion Planner** uses its frozen route vector and a trainable projection. Fixed one-hot segment IDs take the place of graph features so the 15 queries can differ. The planner sees one resampled polyline. Both models use the plan to sample the ground, bound corrections and build the final path.

For each seed from 42 through 46, both fits start with identical shared layers, shuffle order and dropout randomness. They share the same visual evidence, frozen motion GRU, fusion architecture, loss and output. Each fit keeps the epoch with the lowest 5–45 m validation error over 15 epochs. All ten checkpoints are saved before scoring the test drive.

`scores.json` reports each checkpoint and the mean and sample standard deviation of the individual errors. Negative paired differences favor the planner. `predictions.npz` contains the matched frame indices, timestamps, targets, valid masks and paths. The comparison measures each encoder with its own inputs and adapter. The two encoders differ in architecture and access to junctions, so any difference cannot be attributed to pretraining alone. Repeated seeds measure training variability on a single split.

## Proposed spatial fusion

```mermaid
flowchart TD
    rgb["Front camera in color"] --> features["Pretrained RGB features"]
    features --> surface["Road surface and edges"]
    features --> marks["Individual boundaries and paint attributes"]
    features --> areas["Crosswalks, stop lines and striped islands"]
    surface --> bev["Project into a local BEV with camera calibration"]
    marks --> bev
    areas --> bev
    rgb -->|Frozen YOLOP| occ["Vehicle occlusion mask"]
    occ --> bev
    bev --> lanes["Lane corridors, connections and visibility"]
    plan["Matched route and selected branch"] --> nav["RoadGraph plus optional pretrained route features"]
    nav --> fusion["Match each route segment to nearby lane evidence"]
    lanes --> fusion
    motion["Motion GRU"] --> fusion
    fusion --> grid["Score lateral positions or suppress the ribbon"]
    grid --> draw["Project a connected path on the selected branch"]
    occ --> draw
```

Keep color and spatial detail until the marking predictions are made. Generate the BEV using the phone’s own camera geometry. The default grid spans 20 m across and 25 m forward, while the route extends to 75 m. Mark out-of-view and occluded cells separately. Evaluate near-field alignment separately from longer-range guidance.

### What constitutes a lane

| Representation | Example | Role in the ribbon |
| --- | --- | --- |
| Road surface and edges | Pavement, shoulder, curb | Limit where a lane can exist. |
| Boundary instance | A curve shared by two adjacent lanes | Group successive dashes into one boundary. Preserve its identity when the paint changes. |
| Attributes along a boundary | White, yellow or other color, single or double, solid or dashed on each stripe | Describe mixed double lines and changes near a split. Keep an unknown value for each attribute. |
| Other markings | Crosswalk area, stop line, striped divider | Keep crosswalk stripes out of the boundary list. A crosswalk can overlap a lane. |
| Lane segment | Left and right boundary IDs, centerline, possible successors | Preserve both fork branches until the route selects one. |

[BDD100K’s labels](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst#lane-marking) cover crosswalks, curbs, line color, multiplicity, direction and style. [OpenLane](https://github.com/OpenDriveLab/OpenLane/blob/main/anno_criterion/Lane/README.md) includes mixed double lines and tracking IDs. [PersFormer](https://github.com/OpenDriveLab/PersFormer_3DLane) offers monocular checkpoints to evaluate on those boundary types. [LaneSegNet](https://arxiv.org/abs/2312.16108) provides a multi-camera precedent for linking boundaries, centerlines, crossings and connectivity. Train only on attributes available for each example. Review stop lines and striped dividers separately.

### Which parts to reuse

- **Vision.** Keep frozen [YOLOP](https://arxiv.org/abs/2108.11250) as the baseline. Compare a frozen RGB backbone with an identical randomly initialized one before fine-tuning. Evaluate boundary continuity, mistaken crosswalks and wrong branches at matched guidance coverage.
- **Navigation.** [Diffusion Planner’s route encoder](https://github.com/ZhengYinan-AIR/Diffusion-Planner/blob/main/diffusion_planner/model/module/decoder.py#L135-L174) uses point positions and displacement vectors. The [published checkpoint and configuration](https://huggingface.co/ZhengYinan2001/Diffusion-Planner/tree/main) use 25 lane slots with 20 points each and yield one 192-value vector. Match coordinate axes, sampling, padding and normalization before testing it as extra context. Keep selected and allowed exits in the per-segment graph. Consumer routes may lack lane centerlines.
- **Fusion.** Test local BEV samples with the same MLP first. Then compare route-to-image cross-attention and a gate controlling the strength of visual corrections. [SD-RouteFusion, Table II](https://arxiv.org/html/2607.01139v1#S4.T2) reports 8-second average displacement error of 1.96 m for an MLP with all three inputs and 1.82 m for the full model. It predicts driven trajectories. For guidance, a missed exit must not change the active plan. Its [public toolkit](https://github.com/zenseact/SD-RouteFusion) derives routes from future motion, so use the recorded plan for the fork test.

## What the loss weights mean

The [angle model’s training loss](train_ribbon.py#L65-L80) is `weighted_mean(position + 10 × direction) + 12 × mean(correction²)`. The first mean uses target validity, speed and distance. The second includes all output slots, with invalid graph nodes zeroed by the model.

- **Position** uses Smooth L1 against usable points from the reconstructed drive.
- **Direction** compares the predicted and driven segment headings. For nonzero segments the squared distance between unit vectors is `2 × (1 − cos(angle error))`. [MapTR, §3.3 and Table 3](https://arxiv.org/pdf/2208.14437) combines point error with edge direction and sweeps its coefficient. Its task and loss scales differ from ours.
- **Correction** penalizes the rotation away from the planned segment in radians. This favors keeping the map heading even when the map is misaligned. [YawLoss](https://arxiv.org/abs/2011.06679) offers a related idea with a different reference. It compares against the nearest lane heading and excludes intersections.

Treat 10 and 12 as baseline settings. Remove each term separately and then both, keeping the data, seeds, training budget and renderer fixed. Compare early corner cutting, wrong branches, straight-road drift and time without guidance on independent validation locations. [Kendall and Cipolla](https://arxiv.org/abs/1704.00390) learn relative weights for position and orientation. Our position and direction labels come from one trace, so check for redundant gradients before learning weights. Tune the map penalty separately. [GradNorm](https://proceedings.mlr.press/v80/chen18a.html) is an option if jointly trained road and route tasks compete.
