# RibbonNet

RibbonNet adjusts short segments of the planned route using the camera, vehicle motion and nearby intersections. The [live preview](../README.md#experimental-neural-preview) uses it only when you pass `--neural`.

See the [architecture diagrams and related papers](architecture.md) for the current network, a proposed lane representation and the reasoning behind the loss terms.

## Inputs and predictions

- A graph encoder aggregates the selected and alternative intersection arms and passes messages between adjacent five-metre segments. Valhalla supplies the maneuver type, side and chosen exit. A keep or merge label is a map instruction. The network has no lane-level merge or gap supervision.
- A convolutional encoder sees grayscale camera pixels plus pavement, lane paint and vehicle detections from the frozen YOLOP network. Separately, the renderer masks the ribbon inside detected vehicle boxes and uses optical flow between detections. Boxes can miss cars or cover extra pavement. There is no vehicle trajectory prediction.
- A GRU processes 1.2 seconds of yaw rate, forward acceleration and speed. The fused output is a bounded heading correction at each segment. The model has 14,457 trainable parameters. It uses only current or past observations in inference.

The neural USB preview uses the [automatic live mount](../README.md#automatic-camera-calibration) when enabled. With `--no-auto-calibration` and no fixed mount, neural mode estimates pitch from the last 1.5 seconds of gravity readings. It applies 75% of the difference from the default pitch, capped at 5° in either direction. Road grades can bias this estimate. Providing a calibrated `--mount` disables automatic pitch adjustment in the live preview.

## Train and compare

Follow the [project setup](../README.md#set-up-on-macos) and provide the YOLOP weights. Record at least three separate drives with phone video, GPS, motion and a plan. Replace `TRAIN_DRIVE`, `VALIDATION_DRIVE` and `TEST_DRIVE` below with different drive folder names from either `captures/drives/unseen_data/` or `captures/drives/trained/`. Use distinct intersections for independent evaluation.

Feature extraction reads every twelfth frame of `video.mp4` and caches features in `captures/predictions/`. Training uses `routes.csv` when present. Older drives can use `route.json` or `captures/predictions/<drive>/planned_route.geojson`. When a legacy Valhalla plan lacks junctions, training rebuilds them from [local tiles](../README.md#build-routing-tiles) only if the route matches every saved vertex.

```sh
.venv/bin/python -m pip install -r rendering/requirements-routing.txt -r nn/requirements.txt
.venv/bin/python -m nn.ribbon_vision
.venv/bin/python -m nn.train_ribbon \
  --train TRAIN_DRIVE \
  --validation VALIDATION_DRIVE \
  --test TEST_DRIVE
.venv/bin/python -m nn.replay_neural TEST_DRIVE
```

After saving the checkpoint and scores, the trainer moves local `--train` inputs from `unseen_data/` to `trained/`. Validation and test inputs stay in place. The group records training history, while the checkpoint identifies the specific drives used for that model. Renamed drives keep their original IDs for checkpoint metadata and caches.

Training selects the epoch with the lowest validation position error at 5–45 m. The checkpoint and scores go to `captures/predictions/ribbon_net/model.pt` and `model.json`. Each comparison goes to `captures/predictions/<drive>/neural_comparison.mp4`. In these videos the right side includes the longer horizon, gravity-based pitch adjustment and vehicle mask as well as the network. Comparisons show every other video frame at normal playback speed and process every sensor reading. The offline detector samples the current frame every 12 frames, while the USB preview uses the latest completed asynchronous detection.

## LaneFuse offline comparison

[LaneFuse](lane_fuse.py) trains a new RoadGraph, feature projections, gated cross-attention and a heading head. It copies and freezes the reference RibbonNet motion GRU. The two models share the same 15 heading corrections, bounds, training loss, path interpolation and scoring code. The live preview keeps using RibbonNet.

The frozen [Diffusion Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) route encoder uses its EMA weights. The consumer route supplies one proxy centerline sampled at 20 equal-distance points. The other 24 lane slots are empty. The [adapter](lane_features.py) converts right/forward to forward/left and normalizes positions and displacements using the released configuration. RoadGraph retains maneuver and junction choices separately.

The [UFLDv2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) detector supplies up to four boundary curves per RGB frame. The current adapter uses the TuSimple anchor layout. It does not classify line color, dash style or crosswalks. LaneFuse samples those curves, RGB and YOLOP pavement and paint masks at 17 lateral offsets per station from 5 to 25 m. This uses the flat-road camera projection with causal tilt. All 15 route queries can attend to these 85 samples. Camera coverage and vehicle occlusion mask out unavailable observations.

Start with an existing single-drive RibbonNet checkpoint, its adjacent JSON report and dense YOLOP caches for its three drives. The [planner checkpoint](https://huggingface.co/ZhengYinan2001/Diffusion-Planner) and [UFLDv2 ONNX export](https://huggingface.co/shadow-cann/hispark-modelzoo-ufldv2) are separate local assets. Download once. The loader verifies both SHA-256 digests.

```sh
assets=captures/predictions/pretrained_fusion
mkdir -p "$assets/weights"
curl -fL https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/ae5baf1c57229c53f6309332df960ae27d35333f/model.pth -o "$assets/weights/planner.pth"
curl -fL https://huggingface.co/shadow-cann/hispark-modelzoo-ufldv2/resolve/602d021a993d9c89f78655ecbbb5010c4c56fe4b/ufldv2.onnx -o "$assets/weights/lanes.onnx"
run="$assets/pilot"
.venv/bin/python -m nn.compare_lane_fuse --output "$run"
.venv/bin/python -m nn.preview_lane_fuse "$run"
```

Choose a new output directory for each run. The [comparison](compare_lane_fuse.py) takes the split from the saved reference and selects the epoch on validation error at 5–45 m. It saves `lane_fuse.pt` before preparing test features. It leaves the reference and recording folders unchanged. Keep the two frozen assets with the checkpoint for inference.

Both models use today's reviewed masks for evaluation. A historical checkpoint may have trained with different masks. Compare the paired numbers in `scores.json` and the per-frame paths in `predictions.npz`. The [preview](preview_lane_fuse.py) checks that both paths reproduce the saved predictions and renders `comparison.mp4` plus `midpoint.jpg`. Playback includes scored samples only, skipping gaps, with identical camera and vehicle masks and no paint realignment. This is a whole-model comparison. It cannot isolate gains from a particular encoder.

## Compare CondLaneNet with the original paint detector

The [offline comparison](compare_condlane.py) runs the frozen [CondLaneNet-L CULane model](https://github.com/aliyun/conditional-lane-detection/tree/c57b242deea809800d1bb3ec547f12cc357ce95b) and [the original paired-stripe detector](../rendering/lane_guidance.py) on every raw phone frame, before tracking, map filtering or rendering. It leaves the live detector and training caches alone. Use the project environment, FFmpeg for video and a new output directory per drive. Replace `DRIVE_NAME` with a recording folder name. Use `--device cpu` without Apple Metal.

```sh
.venv/bin/python -m pip install -r nn/requirements.txt torchvision==0.29.2
out=captures/predictions/condlane
mkdir -p "$out"
curl -fL https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/CondLaneNet/models/culane/culane_large.pth -o "$out/culane_large.pth"
.venv/bin/python -m nn.compare_condlane DRIVE_NAME --weights "$out/culane_large.pth" \
  --output "$out/replay" --device mps --batch 4 --video
```

The [inference adapter](condlanenet.py) checks the checkpoint digest, scales the CULane top crop to the phone frame height, resizes to 800 × 320 and uses the published BGR normalization and 0.5 peak threshold. It processes each image independently. The released inference code shares mask features with the offset head and retains the last peak within each duplicate group. The adapter follows both conventions.

- `predictions.jsonl` holds phone time in seconds, frame number, source dimensions, original left and right fits and every decoded curve with its seed score. Coordinates use the 640 × 360 analysis image. Each original fit gives x at rows 220 and 300. Each curve contains (x, y) points.
- `coverage.csv` separates the original pair flag, raw curve count, candidate pair flag, rejection reason and sampled positions. The adapter takes the closest curves bracketing image center at row 300 that span both rows. It applies the original slope, width, convergence and center limits to those samples. The original detector fits straight lines from short paint segments and can extrapolate. The adapter only interpolates inside a predicted curve. Either method can extend over the hood.
- In `comparison.mp4`, green curves with dots indicate a candidate pair. Orange curves are other predictions. Check the raw image for missing dividers and neighboring lanes. A pair measures detector availability. Lane identity and planned branch correctness need separate review.

### Track CondLaneNet markings with vehicle motion

Use [the tracker](track_condlane.py) with the same recording and its saved `predictions.jsonl`. Replace the example interval with the first and last frame of a gap. The tracker warms up on up to 60 preceding frames. Leave one timestamp after the last scored frame to measure the final duration.

```sh
.venv/bin/python -m nn.track_condlane DRIVE_NAME "$out/replay/predictions.jsonl" \
  "$out/tracking" --start 120 --end 209
```

The [replay clock](../rendering/replay_planned.py) requires both measurement and receipt by the current frame. GPS speed and forward acceleration give travel. The gyro component along gravity gives yaw. The tracker moves ground points into the new camera frame along a constant-curvature arc. It uses the recorded mount or the [causal gravity estimate](preview_ipm.py). It never reads the offline trajectory, calibrated future poses or route targets.

Each accepted CondLaneNet pair starts or replaces two tracks. A single observation can refresh one side if it is the only curve within 0.6 m of its prediction at 8, 10 and 12 m. Otherwise that side can persist for up to 0.5 s while its observed extent covers all three distances. A timing break or stale motion clears history. The bottom 30% of the image and points beyond 25 m are excluded from ground projection. Pairs must bracket the vehicle at 8 m with an estimated width of 2.2–5 m and stay ordered at all three distances. These are exploratory limits on a flat road. At a split the tracked markings can straddle more than one lane.

`frames.csv` records the original `paint` and `cond` flags, motion increments, estimated widths, source frames, ages and acceptance reasons. The four controls share the same age and geometry checks.

| Column | Move with travel and yaw | Refresh individual markings |
|---|---|---|
| `static` | No | No |
| `coast` | Yes | No |
| `hold` | No | Yes |
| `motion` | Yes | Yes |

`tracks.jsonl` includes projected left and right points in 640 × 360 pixels even when the pair fails. Consult the corresponding flag before using a pair. `summary.json` reports frame counts and all gaps in seconds. Inspect placement on the raw image separately, especially when a new divider appears.

## Reading the scores

The reference trajectory is reconstructed offline from future GPS and motion. It is a noisy training target. Scores measure mean Euclidean distance in vehicle coordinates over matched frame/distance pairs before camera projection, paint alignment and occlusion masking. Both methods use the same evaluation distances, including an extended geometric baseline for 50–75 m. A turn sample has over 25° of cumulative planned heading change within 30 m. Samples overlap heavily. One turn can produce dozens of samples.

For new training and evaluation runs, a route change or loss of match ends the usable future path. A conservative buffer excludes the preceding two seconds or 15 m of travel, whichever covers more distance. This reduces the chance of using a missed turn as the requested turn. It can also exclude valid targets on wide roads. Keep the original recordings and review branch choices separately.

## Prepare and review training targets

Run `.venv/bin/python -m nn.prepare_drive DRIVE_NAME` before fitting. The latest recording is the default. Inspect `captures/predictions/<drive_id>/coverage.json` and `samples.npz`. Rerun after changing a review. The trainer rebuilds labels with the same [sample builder](prepare_drive.py) and reuses the cached camera features. It checks both replay and the synchronized live match when available. A wide or missing live match vetoes a replay match, even between sampled frames.

- `driven_xy` and `driven_valid` describe offline GPS and IMU estimates at 5 m steps through 75 m. On long recordings the gyro reference follows a slow estimate from nearby GPS displacements. The plan never enters that estimate.
- `route_target_valid` selects which driven points can supervise the active plan. `review_excluded` identifies the points removed by review after automatic screening. Both are label masks. The route graph, raw observations and driven trace stay separate.
- For a late match failure, add one JSON object per line in `captures/labels/<drive_id>/events.jsonl`. Use the original drive ID, the recorded revision and inclusive raw frame indices. The following example is illustrative.

```json
{"drive":"drive_example","revision":3,"start_frame":300,"end_frame":460,"intended_exit":"right","actual_exit":"left","exclude_from_frame":384}
```

The example suppresses route labels from frame 384 through 460. Earlier views on that revision keep only targets short of the distance reached at frame 384, even if the view predates frame 300. Omit `exclude_from_frame` for an observation with no masking effect. The entire event must fall within one revision. Split reviews at revision changes. Keep uncertain exits, occlusions and candidate polygons unscored.

Only independently verified occupied lanes go in `lanes.csv` beside the event log. The columns are `start_frame,end_frame,lane,count`, with one-based lanes from the left. Keep provisional rows in `lane_candidates.csv`. The trainer does not use these as route targets. Use reviewed drives for development and keep repeat visits together when choosing validation and test locations.

Run `.venv/bin/python -m unittest nn.test_route_targets` to check label handling. An optional regression test compares two specific development recordings with their prepared samples. It reads the drive names from the `missed_exit` and `fork` keys in the local file `captures/labels/route_regression.json`. Without these fixtures the synthetic tests still run.

## Experimental bird’s-eye views

[IPMEncoder](ipm.py) uses inverse perspective mapping (IPM) to project raw RGB frames onto a flat road. It runs separately from RibbonNet. The preview requires PyTorch and the phone recording, including `video.mp4` and `timestamps.csv`. It works without a route, GPS fixes, YOLOP weights or a checkpoint.

```sh
# Four samples from the latest phone recording
.venv/bin/python -m nn.preview_ipm

# Specific zero-based video frames from a drive
.venv/bin/python -m nn.preview_ipm DRIVE_NAME --frames 120 240 360
```

Look in `captures/predictions/ipm/<drive_id>/` for each frame’s RGBA PNG, side-by-side JPEG and JSON settings. Repeating a frame replaces its exports. The PNG covers 10 m left and right of the camera and 25 m forward at 5 cm per pixel by default. Change the grid with `--width-m`, `--forward-m` and `--pixels-per-m`. The origin is below the lens at the bottom centre, with forward up. Alpha indicates camera coverage. It includes objects blocking the road.

The preview uses the recorded mount and frame-aligned lens intrinsics when available. Frames with a ready automatic mount use that exact pose (source `live_auto`). Before setup completes, IPM can still show a diagnostic estimate from gravity or the default mount. With the default mount it estimates pitch and roll from up to 1.5 seconds of prior phone gravity measurements. Missing lens data falls back to the mount’s horizontal field of view. Pass a [fixed mount JSON](../README.md#replay-the-driven-path) via `--mount PATH` to override the lens and pose. Scale is approximate without calibration. Hills and banking can distort the road, and vehicles and other raised objects stretch away from the camera.

For a model experiment, build a lookup with `GroundGrid().sampling_grid(camera, (height, width), intrinsics_px)`. Use one lookup per pose, or reuse one for fixed geometry. `IPMEncoder.project(rgb, grid)` takes a floating-point RGB batch in `[0, 1]` with shape `B × 3 × H × W` and returns RGB plus coverage. The preview uses this deterministic step. Calling `IPMEncoder()(rgb, grid)` also runs a new, untrained CNN that returns 24 features per frame. Training and live inference still use the original encoder.

### Calibrate IPM from a drive

For [automatic live calibration](../README.md#automatic-camera-calibration), the Mac reuses the optical flow, vehicle masking and mount fit below. It restricts each measurement to data received by the frame and uses no future tilt smoothing. The rolling fit keeps up to 64 valid pairs and reserves every fifth pair to check the projection. At least 70% of fit pairs must agree, with at least 20 accepted. The median absolute deviations must stay within 1.5° per angle and 0.20 m for height. The median check error must be at most 4 px with at least 70% of checks within 6 px. These are experimental limits for 720p video. The live renderer holds the accepted mount and monitors further observations for changes.

For a fixed landscape phone, record the forward video, GPS speed with speed accuracy and Core Motion. Include several straight stretches with visible pavement at over 4 m/s. Use a separate recording after moving the mount. This offline experiment uses future measurements, the existing YOLOP weights and PyTorch. It runs without a route, a checkpoint or manual labels.

```sh
.venv/bin/python -m nn.calibrate_ipm DRIVE_NAME
.venv/bin/python -m nn.preview_ipm DRIVE_NAME --kalman --frames 120 240 360
.venv/bin/python -m nn.compare_ipm DRIVE_NAME --kalman
```

Use `--all` in place of the drive name for calibration to fit each recording separately. The first command saves `calibration.json` with the mount and held-out checks, plus `poses.csv` with frame time, tilt, speed and sampled pair roles in `captures/predictions/ipm_calibration/<drive_id>/`. The second writes the camera, original and filtered views side by side, a filtered RGBA PNG and settings to `ipm_kalman/<drive_id>/` under the predictions directory. The optional third command writes route comparisons to `ipm_kalman_routes/`. Rerun the preview and route commands after recalibrating. Omitting `--kalman` keeps the original preview behavior.

1. [Motion processing](ipm_calibration.py) aligns the phone clocks and estimates speed lag from acceleration. A Kalman filter predicts speed and accelerometer bias between GPS fixes, weighting each speed by its reported uncertainty. The integrated speed sets the distance scale. Turns, stops, stale fixes and uncertain intervals cannot update the mount.
2. [Calibration](calibrate_ipm.py) samples up to 300 short pairs. It masks detected vehicles, tracks corners in both directions and removes gyro rotation. The point where the flow lines meet estimates the travel direction. The expansion of pavement features over the estimated distance provides height. An extended Kalman filter combines consistent observations into a pitch reference, yaw and height. Roll uses the median gravity angle. Two tilt filters follow the gyro and correct drift with gravity. They subtract slow tilt changes over ±12 m as an approximation for road grade and bank.
3. At least five consistent pairs spanning three seconds and at least half the fit candidates are required. Fewer than ten accepted pairs gives a `limited` fit. With insufficient evidence, `tilt_only` keeps the original height and yaw and filters gravity and gyro tilt without grade correction. The thresholds and noise levels are experimental.

Every fifth usable visual pair is reserved for a check. For each, the two camera estimates predict where the same road points should appear after the measured motion. The score is the median pixel error in the rotation-compensated second view, then the median across pairs. Both estimates share the same motion data. This tests consistency on selected straight intervals. It cannot establish absolute accuracy in metres, correct branch selection or performance on a new drive.

The lens uses logged intrinsics in decoded pixel coordinates where available, otherwise the configured field of view (72° by default). The fit assumes a flat local road and a rigid mount. Lens errors, moving objects, banking and changing grades can bias it. The live renderer and training pipeline do not read these offline poses.

### Check IPM alignment between frames

After calibration, run `.venv/bin/python -m nn.validate_ipm DRIVE_NAME` or use `--all`. The [validator](validate_ipm.py) excludes every 12-frame window sampled by the mount estimator, including rejected pairs and reprojection checks. It samples up to 120 other windows per drive (`--max-pairs`) with reliable motion and roughly 2 m of travel in at most 0.35 s. It includes turns above 3.5°/s in either direction.

For each tracked pavement point, project both observations onto the ground. Use the same phone speed and gyro turn angle to move the second observation into the first frame along a circular arc. The remaining separation is **drift**. Smaller is better. The two camera models share tracks within both 20 × 25 m grids. The range bands use the mean of their two initial forward estimates. Each band needs at least five tracks per pair. A pair can contribute to several bands.

The output reports the median of per-pair medians. Per-drive JSON in `captures/predictions/ipm_validation/` includes total, absolute lateral and absolute forward drift in metres. Compare `raw` with `all` to see how much track selection matters. The latter excludes the bottom fifth of either image and requires downward motion over 0.004 and total motion over 0.008 in normalized image coordinates after gyro compensation. These experimental cuts reduce matches on the hood and ambiguous paint but can also discard valid features.

The range summaries also show signed forward error (`signed_forward_m`), vehicle travel and observed pixel displacement (`shift_px`, before gyro compensation). Positive error means the point ended up farther ahead than expected after accounting for motion. If that error approaches the distance travelled and nearby features barely move in the image, inspect the matches. A tracker can slide along a continuous stripe or follow the edge of a headlight beam. The bottom crop can discard the true endpoint of a fast-moving feature while admitting a slower false match. Check distinct dash ends in both frames before adjusting the mount.

This measures repeatability within a recording. Nearby frames share sensor estimates and the offline tilt filter uses future data. Optical flow errors, shadows, raised objects and changing grades can all affect the score. For a crosswalk, compare the change in projected stripe length across the approach with the frame-to-frame changes. A projected stripe can shrink as the car approaches even when consecutive frames look steadier. Use independently measured ground marks to check absolute scale and lateral placement.

### Compare Lift-Splat-Shoot with calibrated IPM

For offline experiments, install the extra packages with `.venv/bin/python -m pip install -r nn/requirements-lss.txt`. Save the [authors’ LSS vehicle checkpoint](https://github.com/nv-tlabs/lift-splat-shoot#pre-trained-model) locally as `captures/predictions/lss_comparison/nv-lss.pt` (SHA-256 `4543030a339face9facb5651eb8f29add3407f8c7108f9eb21b0f8bceec921a0`). Run calibration first. Choose frames from that drive.

```sh
.venv/bin/python -m nn.compare_lss DRIVE_NAME \
  --checkpoint captures/predictions/lss_comparison/nv-lss.pt --frames 0 12
```

The [comparison](compare_lss.py) writes JPEG panels and NumPy arrays under `captures/predictions/lss_comparison/<drive_id>/`. Both sides use the same image crop, lens, Kalman pose, frozen camera features and frozen vehicle decoder. IPM samples features at ground intersections. The [LSS adapter](lift_splat.py) partitions each 64-channel feature across 41 optical depths from 4 to 44 m, then sums contributions by voxel. Each decoder output is cropped to 20 m across and 25 m ahead at 0.5 m per cell. The head was trained with LSS and several cameras. The IPM input changes the feature distribution. Use these vehicle maps for inspection only.

To check pavement repeatability, supply `--marks PATH.csv` with or without `--frames`. Each row identifies **one static point** under the header `start,end,u0,v0,u1,v1`. Use zero-based frame numbers and original video pixel coordinates. The output `marks.csv` compares the calibrated plane intersection with the mean of the bilinearly sampled depth distribution, using the same ego motion as the IPM validator. The summary includes marks visible to both methods with reliable motion, even if a prediction falls outside the display grid. Check `both_in_grid` separately. The depth spread is a diagnostic. The [LSS training objective](https://arxiv.org/abs/2008.05711) allows one feature to influence several cells, so these weights need not predict metric ground depth. A road comparison needs independent pavement or corridor targets and an equally trained head for each method. This experiment leaves navigation, training and trajectory selection unchanged.

### Compare routes on the same BEV

After exporting frames, run `.venv/bin/python -m nn.compare_ipm` to build `captures/predictions/ipm_routes/index.html`. Pass a drive name to generate a separate gallery for that drive. The original IPM files stay unchanged. Each comparison shows the raw BEV, the planned route in blue and the estimated driven path in orange. The plan is also saved as a full-resolution PNG with the original camera coverage mask.

Blue uses the geometry-only navigation path, anchored at the car and rotated using its estimated heading. Replay follows saved route changes and uses only sensor measurements available at the frame. The gallery separates legacy plans from `planned_route.geojson` and skips frames without a reliable match. Orange uses later GPS and motion data for comparison only. Differences can reflect map error, sensor drift, camera calibration or a real departure from the plan. Neither path establishes the lane centre.
