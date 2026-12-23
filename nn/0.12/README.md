# Ribbon 0.12

This version reconstructs the driven path from future frames on [iPhone](phone_labels.py) and [Bench2Drive Mini](mini_labels.py). The predictor and Mini training procedure carry over from 0.11. Future poses, reference pixels, masks and offline calibration are supervision data only. They must never enter the streaming model.

## iPhone reference paths

Follow the [setup](../README.md#setup) and prepare [phone masks](../README.md#phone-data-utilities) once. Choose an unused output folder. Use `--drive NAME` for a single recording or `--all` to process recordings separately without changing their split.

```sh
.venv/bin/python nn/0.12/phone_labels.py --all \
    --output captures/predictions/ribbon_012/new_phone_run
```

For each frame, ask where the phone will be after another 2, 4, …, 60 m of travel. Interpolate between the two future frames bracketing each distance. Subtract the current position, rotate into the current right/forward axes and project through the **current** camera. This follows the distance sampling of [OLRA, section IV-A](https://arxiv.org/html/2606.16101v1#S4.SS1). OLRA uses nuScenes ego poses. Phone poses are estimates. These labels describe the driven path, including turns after a stop and deviations from the navigation plan.

1. [GPS and IMU replay](../../rendering/trajectory.py) combines measured speed, position and gravity-referenced gyro motion. The [odometry pass](odometry.py) tracks corners on likely pavement from the later image back to the earlier image. Use up to four frames per step, shortening the interval to keep travel within 1.25 m whenever the frame rate permits. Vehicle masks, a return flow check and a robust planar motion fit reject suspect tracks. The estimated mount height sets metric scale. Paired ground locations constrain translation and yaw.
2. Blend accepted visual increments with phone motion. The maximum gains are 0.55 for translation and 0.20 for yaw. Distribute increments across raw frames by measured travel. Remove slow drift relative to the phone solution with symmetric smoothing over distance. GPS/IMU supplies motion where visual evidence is missing. A stopped car accumulates no distance. A reverse interval, invalid pose or frame gap over 150 ms breaks a trace. Never extrapolate past the end.
3. Save the full driven path before opening any planned route. In a separate pass, restrict the Ribbon targets to existing match and review rules and recheck their cutoffs at the new arc length. Require an in-frame pixel outside detected vehicles and visual support over at least half the traversed distance. This threshold is a conservative experiment setting. Remaining unknown occlusions, grade, motion of the phone and errors in the mount or assumed lens can still bias the labels.

Each successful recording has a local folder in the run. The manifest records its split, route source, calibration and counts. Skipped clips have a reason. A retrospective plan is development data and gives no independent evidence of driver intent.

| File | Fields and interpretation |
| --- | --- |
| `odometry.npz` | `frame` gives edge endpoints. Each adjacent pair has track counts, median retained round trip in pixels at 640 px width, fit residual, translation, yaw and inlier count. Zero inliers means no accepted visual update. |
| `poses.npz` | Raw-frame timestamps in seconds, east/north positions in metres, heading clockwise from north in radians, cumulative travel, visually supported travel, ground-to-pixel matrices and image shape. |
| `future.npz` | All frames × 30 distances. Each `valid` point has `right_forward_m`, end index `future_frame` and interpolation `fraction` between that index minus one and that index. `vo_fraction` is supported travel divided by station distance. `uv` holds original column and row only when `in_frame`. Missing future indices are −1. Missing coordinates are NaN. |
| `ribbon.npz` | Every twelfth frame × 15 stations from 5–75 m. The same fields plus independent `route_eligible`, `vehicle_masked` and final `target_valid` masks. Use only `target_valid` for the trajectory loss. `target` contains 320 × 180 column and row indices or −1. Drives without a plan retain the driven trace but supply no route targets. |

## Bench2Drive Mini ground-truth ribbons

Use [mini_ribbons.py](mini_ribbons.py) to export the actual driven centerline in the front camera. This uses the existing Mini release, the [model dependencies](../README.md#setup) and FFmpeg. No model weights are needed. Choose an unused folder.

```sh
.venv/bin/python nn/0.12/mini_ribbons.py \
    --output captures/predictions/ribbon_012/new_mini_ribbons
```

For each image, project the vehicle's subsequent 3D positions through the current simulator camera. Follow successive segments for up to 75 m, stopping at the end of the clip. Keep elevation and turns. The line follows the driven path, which can diverge from the navigation plan or lane center.

`index.csv` pairs each unmodified RGB image with its labels. Resolve `rgb` under the Mini dataset root and the remaining file paths under the export directory. Each town stays in its original split. Use only `train` to fit parameters.

| Export | Meaning |
| --- | --- |
| `line/*.png` | One-pixel centerline at 1600 × 900. Foreground is 255, background is 0. Includes the projected path behind obstacles. |
| `visible/*.png` | Same line restricted to simulator road and road-line pixels. Exclude masked path pixels from visible-line loss. Empty masks can result from missing future travel or occlusion. |
| `stations.npz` | One row per frame and 15 columns at 5 m intervals through 75 m. `uv` holds native column and row, including hidden points, or NaN outside the image. `future_valid` and `in_frame` record availability. `route_eligible` also requires plan coverage and agreement within 1.5 m. `target_valid` adds the road visibility condition. `target` holds 320 × 180 column and row indices or −1. |
| `previews/` | One JPEG per town and an MP4 for each split at nominal 10 fps. Teal shows the visible line, orange shows the excluded part and white dots mark eligible Ribbon stations. Only the previews use thicker strokes. |

The [trainer](train.py) computes station labels from the simulator by default. It can instead [read the exported stations and exclude reviewed points](#training-with-audited-stations). Both paths apply a shared availability mask across the pose variants. The PNGs are for dense line supervision. The [sensor reconstruction](#bench2drive-mini-reference-paths) below is a separate experiment.

## Bench2Drive Mini reference paths

Install the [model dependencies](../README.md#setup) and supply the YOLOP weights for pavement and vehicle masks. Use a new output folder. Add `--download` to fetch missing Mini archives. The default dataset root is `data/bench2drive_mini`.

```sh
.venv/bin/python nn/0.12/mini_labels.py \
    --output captures/predictions/ribbon_012/new_mini_run
```

The [Mini adapter](mini.py) reads front RGB, camera calibration, reported GPS, compass, speed and gyro. It assigns 0.1 s between frames because the clips lack per-frame timestamps. The sensor tracker accounts for the antenna offset. The generator converts CARLA east/south coordinates to east/north, tracks pavement with the same backward flow and fusion as on the phone, and projects onto the current camera using its rigid mount and a flat road. It excludes simulator poses, world-to-camera transforms and semantic labels from the estimates.

Each town has the four files above plus `gps_imu.npz`, the same 2–60 m trace with visual updates disabled. Both traces are independent of the route. Mini exports `ribbon.npz` at **every frame**. A separate filter checks that each station falls within the plan and within 1.5 m of the corresponding near-command path. It also requires an in-frame pixel outside detected vehicle boxes and at least 50% visual support by distance. The plan is reconstructed from the whole clip. These offline labels remain separate from the simulator supervision used by the trainer. Generation leaves the predictor and checkpoints unchanged.

## Inference

### DINOv2 with GPS and IMU

Use [DinoPipeline](pipeline.py) for the Base 50 DINOv2-S/14 checkpoint. The tracker uses GPS, heading, speed and gyroscope measurements. Camera calibration determines the projection. This path takes no lane observations and has no occupancy-based map shift. The original Base training inputs included a lane pose fitter. It accepted no lane observations on the earlier iPhone test drive.

```text
GPS + IMU → vehicle pose ──┐
Navigation route ──────────┴→ sample 15 stations → RoadGraph + camera projection → queries
                                                                                    ↓
Camera RGB → frozen DINOv2-S/14 → pool patches → 84 visual tokens ───────────→ cross-attention
                                                                                    ↓
                                                              3 path scores + pixel distributions
```

Install the DINOv2 package or add the local DINOv2 source root to `PYTHONPATH` alongside `nn/0.12`. Supply local ViT-S/14 and Base 50 DINOv2 head weights. The separate [RGB checkpoint interface](#use-one-frame-at-a-time) remains available for older models.

```python
from pipeline import DinoPipeline
from pose import Reading, Route

pipe = DinoPipeline.load(head_path, Route(plan_xy), backbone_path)
for image_rgb, camera, t, x, y, yaw, speed, yaw_rate in frames:
    frame = pipe.step(image_rgb, Reading(t, x, y, yaw, speed, yaw_rate), camera)
    map_xy, predicted_xy = frame.source_lines()
    heatmaps = frame.prediction.pixels()  # [1, 15, 180, 320]
```

The [PyTorch head](ribbon012.py) is `FeatureRibbon`, a subclass of `Ribbon012`. Feed it four tensors for batched inference.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Pooled DINOv2 features | B × 384 × 7 × 12 | 336 × 196 RGB, 14 × 24 patches, 2 × 2 average pooling |
| Route nodes | B × 15 × 8 | 5 m spacing, direction, curvature, maneuvers and validity |
| Junction arms | B × 15 × 6 × 5 | Up to six incident edges per station when available |
| Projected map | B × 15 × 2 | Normalized camera pixels, with missing stations masked |

A 1 × 1 convolution, GroupNorm and SiLU turn the pooled features into 84 tokens of width 48. [RoadGraph](../shared/road_graph.py) produces a 24-value embedding per station. A linear layer combines it with two direction values and the reciprocal station index. Adding the projected map embedding gives 15 queries of width 48.

Four heads attend to the image. Three favor patches close to the projected point at different scales. One has no spatial bias. The network concatenates each query and its context and uses a 96 → 64 → 64 MLP. A masked average gives three scores for the whole trajectory. Each station predicts horizontal and vertical center offsets and spreads for each candidate.

New DINOv2 heads start on the projected map and learn **uncapped horizontal and vertical corrections**. The center is `uv + 0.10 * raw` in normalized image coordinates. The scale preserves the previous slope at zero. For example, a horizontal output of −3 moves the center left by 30% of the frame width. No lane detector sets the direction or magnitude. The state dictionary stores `linear_offsets`. Older weights lack this field and automatically use their original `0.10 * tanh(raw)` decoder. Train a fresh `FeatureRibbon()` to learn larger corrections. Use `FeatureRibbon(linear_offsets=False)` for a matched capped control.

The row and column softmaxes still assign probability only to image pixels. A center outside the frame gives a peak at the corresponding edge. The path probabilities weight the three candidate distributions. Missing or offscreen **map projections** still have zero mass. For a drawable line, `source_lines()` selects the most probable whole path and maps its peaks back to the original frame.

### Historical RGB pipeline

A front camera serves two roles. Painted lane boundaries help locate the vehicle on the planned route. After the pose update, the route queries attend to the original RGB image to refine the trajectory in camera pixels. This is an offline navigation experiment. The live driving preview is separate.

```text
GPS + compass + speed + gyro ───────────────┐
Planned route ──────────────────────────────┤
RGB → frozen road and lane detector ────────┤
                                           ↓
                              Position and heading fit
                                           ↓
                        Transform and resample the plan
                                           ↓
                          Project stations + encode graph
                                           ↓
RGB → trainable visual encoder ─────→ Cross-attention
                                           ↓
                          Three paths and pixel probabilities
```

## RGB pose and projection

The [tracker](pose.py) borrows the route and lane alignment idea from [OLRA](https://arxiv.org/abs/2606.16101v1). It is an adaptation. OLRA initializes with GPS and includes a temporal jerk term. This implementation continues to use bounded GPS innovations and carries the previous correction forward with a decaying motion prior. It runs three robust Gauss–Newton updates on the current position and yaw.

1. Use speed and yaw rate to predict the next pose. Blend the heading with the compass and account for the GPS antenna offset. This provides an independent GPS/IMU baseline.
2. Run the frozen [segmentation model](pretrain.py) on the current RGB image. Intersect rays from paired paint peaks with the local ground plane at 5–24 m. Require plausible lane width, enough support and road under the center of the image. No image is warped into BEV.
3. Transform the observed lane centers into map coordinates under the candidate pose. Minimize signed distances to the nearest route segments, measured along each segment's normal. Weight observations by paint confidence, local direction agreement and a robust penalty. The motion prior constrains position and yaw. Straight markings lose weight when the intended route turns away.
4. Reject ambiguous observations and fade the previous correction toward the GPS/IMU baseline. The maximum change from that baseline is 1.25 m and 0.025 rad. An out-of-order reading or interval over 0.4 s resets the history. Start a new pipeline when the route changes.
5. Recompute nearest route progress, local coordinates, road-graph features and projected pixel anchors from the corrected pose. The projection uses the camera intrinsics and rigid mount. Both the graph and the image anchors therefore respond to the same pose change.

The fit depends on local flat ground and a lane-like planned centerline. A road-level route, a lane change or parallel road can violate that assumption. Nearest-segment matching has no global branch disambiguation. Along a straight road, lane paint alone provides little information about distance traveled.

## RGB cross-attention

[The trajectory model](ribbon012.py) receives the corrected graph and pixels, and processes the full 192 × 108 RGB view again. It starts with a copy of the detector CNN weights. Only this second copy is fine-tuned during trajectory training. The first detector remains frozen so the pose and the projection cannot change as the second branch learns.

The [map encoder](../shared/road_graph.py) builds one query every 5 m up to 75 m. Three attention heads favor image tokens near the projected station at different scales. A fourth head attends globally. Each of three path candidates predicts bounded pixel corrections and separate row and column softmax distributions on a 320 × 180 grid. The model scores each candidate once for the whole path. Training marginalizes the three candidates under the masked trajectory likelihood.

## Training

Install the [model dependencies](../README.md#setup). From the repository root, choose unused run names. Each training run writes reports to the output path and checkpoints to `nn/0.12/weights/<run-name>/`. The lane detector is bundled into both trajectory checkpoints.

```sh
runs=captures/predictions/ribbon_012
.venv/bin/python nn/0.12/pretrain.py --download --output "$runs/mini_lanes"
.venv/bin/python nn/0.12/train.py --segmenter nn/0.12/weights/mini_lanes/segmentation.pt \
    --output "$runs/mini_run" --blank-control --epochs 20 --seed 42
```

The first command checks the [Mini manifest](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/docs/bench2drive_mini_10.json) and downloads missing archives to `data/bench2drive_mini/`. It trains on road and road-line labels and selects by mean foreground IoU. A compatible 0.10 Mini segmentation checkpoint with the same split can also initialize this experiment. The blank control uses the same initialization, order and corrected poses. It zeros only the normalized image tensor for the second CNN, leaving the lane detector active. Each run selects its own lowest 5–45 m validation error.

The [Mini adapter](mini.py) uses six training towns (01, 03, 11, 12, 13, 15), two validation towns (04, 10HD) and two test towns (02, 05). It reconstructs an offline surrogate plan from the clip's ordered near-command waypoints. In a streaming application the planned route must already be available. The supplied plan contains no alternative arms. The [collector](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/tools/data_collect.py) places GPS 1.4 m behind the vehicle origin. The adapter uses a nominal 0.1 s interval because frame-level timestamps are absent.

The [sample builder](samples.py) runs the tracker for every frame including those with no training label. It replays three independent streams per clip with the reported GPS and a fixed additional offset of 0.5 m left or right in vehicle coordinates. A GPS offset to the left moves a straight route to the right in the vehicle frame. The simulator pose, future expert trace and ground-truth semantic images are reserved for scoring and supervising the trajectory. The reference keeps road and road-line pixels within 1.5 m of the planned route at the true pose. This favors plan-following examples. All methods score the same visible, in-frame stations across the three streams.

### Training with audited stations

To train with an existing point review, supply both the simulator export directory and its exclusion CSV. Use a new run name.

```sh
runs=captures/predictions/ribbon_012
.venv/bin/python nn/0.12/train.py --segmenter nn/0.12/weights/mini_lanes/segmentation.pt \
    --ribbons "$runs/new_mini_ribbons" --exclude-points "$runs/new_mini_audit/flagged_points.csv" \
    --output "$runs/new_audited_run" --blank-control --epochs 20 --seed 42
```

Use one row per excluded station with columns `split,town,frame,station_m,column,row`. Frame numbers start at zero. Column and row are the original 1600 × 900 target coordinates rounded down. The loader checks each exclusion against the matching eligible station. It keeps other distances in the same frame, including those sharing a grid cell. The tracker processes every frame. The loss and scoring masks exclude the flagged points in all GPS variants. No audit data enters the model inputs.

In `coverage.json`, town counts show exclusions, eligible points after exclusions and usable points after checking all pose variants. Split totals count all three GPS variants. The checkpoints include fingerprints of the export manifest and the exclusion CSV for paired evaluation. The label files remain unchanged.

## Use one frame at a time

The following example uses the historical RGB checkpoint with a paired-paint pose update. Use `DinoPipeline` above to bypass lane fitting.

Set `PYTHONPATH=nn/0.12` when running Python from the repository root. Pass a metric map polyline, a calibrated mount and timestamped motion observations. Use CARLA axes, with x east, y south and radians increasing clockwise from x. The mount maps camera forward, right and up into the corresponding vehicle axes. GPS x and y refer to the antenna. Set its forward and right offsets relative to the vehicle origin in metres.

```python
from pipeline import RibbonPipeline
from pose import Camera, Reading, Route

route = Route(plan_xy)
camera = Camera(intrinsic, cam2ego, width, height)
pipeline = RibbonPipeline.load("nn/0.12/weights/mini_run/model.pt", route)
for image_rgb, time_s, x, y, yaw, speed, yaw_rate in frames:
    reading = Reading(time_s, x, y, yaw, speed, yaw_rate, antenna_forward=-1.4)
    frame = pipeline.step(image_rgb, reading, camera)
    pose = frame.pose.corrected
    map_pixels = frame.plan.pixels
    path_probabilities = frame.prediction.probabilities
    pixels = frame.prediction.pixels()
```

The [frame interface](pipeline.py) accepts uint8 RGB and returns the baseline and corrected pose, observation count, graph, projection and predicted distribution. The dense output has shape 1 × 15 × 180 × 320. Each planned station sums to one. Unavailable stations sum to zero. The probability maps are experimental and have no safety calibration.

## Normalize a phone camera

[ForwardView](camera_view.py) optionally gives the image encoder and the projected map the same level, forward view with a 70° horizontal field of view. Supply a mount and lens in the decoded image orientation for each exposure. The [live mount estimator](../../README.md#automatic-camera-calibration) estimates height and angles. Measure the forward and lateral offsets of the lens and GPS receiver from a common vehicle reference. Positive values point forward and right. For a phone serving as both camera and receiver, using the same position for both is a first approximation. A separate receiver needs its own position.

```python
from camera_view import ForwardView, phone_camera
from pose import Reading

camera = phone_camera(
    mount, image_rgb.shape, lens=[fx, fy, cx, cy],
    forward_m=lens_forward_m, right_m=lens_right_m,
)
reading = Reading(
    time_s, x, y, yaw, speed, yaw_rate,
    antenna_forward=gps_forward_m, antenna_right=gps_right_m,
)
frame = pipeline.step(image_rgb, reading, ForwardView(camera))
map_pixels, predicted_pixels = frame.source_lines()
```

Pass the original RGB frame to `step`. The pipeline rotates the image rays using the measured yaw, pitch and roll and matches the training lens before processing the image. The optical center stays at the physical lens. Translation enters the 3D projection and the tracker subtracts the rotated antenna offset from each GPS position. If GPS positions already refer to the vehicle origin, leave both antenna offsets at zero. Omitting `lens` uses the mount's horizontal field of view and assumes centered optics.

`frame.plan` and the probability grid stay in the model view. `source_lines()` returns the corrected map and the highest-probability whole path in original video pixels. Break the overlay at NaNs. Rays outside either image are unavailable for map anchors and lane fitting. For a separately cached encoder, extract fresh features from `view.warp(image_rgb)` and project the route with that same `view`. Use `view.to_source` after decoding to full-resolution view pixels.

This rotation handles angular changes without estimating scene depth. The camera still sees the world from its actual position. A single rotation cannot undo parallax, recover hidden pixels, correct an inaccurate GPS fix or locate a lane within the mapped road. Road projection still assumes locally flat pavement. The phone reference exporter traces the phone's motion, so the original reference remains an estimate of that path.
