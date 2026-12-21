# Ribbon 0.12

The predictor and Mini training procedure carry over from 0.11. Future poses, reference pixels, masks and offline calibration are supervision data only. They must never enter the streaming model.

## Inference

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

## Pose and projection

The [tracker](pose.py) borrows the route and lane alignment idea from [OLRA](https://arxiv.org/abs/2606.16101v1). It is an adaptation. OLRA initializes with GPS and includes a temporal jerk term. This implementation continues to use bounded GPS innovations and carries the previous correction forward with a decaying motion prior. It runs three robust Gauss–Newton updates on the current position and yaw.

1. Use speed and yaw rate to predict the next pose. Blend the heading with the compass and account for the GPS antenna offset. This provides an independent GPS/IMU baseline.
2. Run the frozen [segmentation model](pretrain.py) on the current RGB image. Intersect rays from paired paint peaks with the local ground plane at 5–24 m. Require plausible lane width, enough support and road under the center of the image. No image is warped into BEV.
3. Transform the observed lane centers into map coordinates under the candidate pose. Minimize signed distances to the nearest route segments, measured along each segment's normal. Weight observations by paint confidence, local direction agreement and a robust penalty. The motion prior constrains position and yaw. Straight markings lose weight when the intended route turns away.
4. Reject ambiguous observations and fade the previous correction toward the GPS/IMU baseline. The maximum change from that baseline is 1.25 m and 0.025 rad. An out-of-order reading or interval over 0.4 s resets the history. Start a new pipeline when the route changes.
5. Recompute nearest route progress, local coordinates, road-graph features and projected pixel anchors from the corrected pose. The projection uses the camera intrinsics and rigid mount. Both the graph and the image anchors therefore respond to the same pose change.

The fit depends on local flat ground and a lane-like planned centerline. A road-level route, a lane change or parallel road can violate that assumption. Nearest-segment matching has no global branch disambiguation. Along a straight road, lane paint alone provides little information about distance traveled.

## Cross-attention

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

## Use one frame at a time

Set `PYTHONPATH=nn/0.12` when running Python from the repository root. Pass a metric map polyline, a calibrated mount and timestamped motion observations. Use CARLA axes, with x east, y south and radians increasing clockwise from x. The mount maps camera forward, right and up into the corresponding vehicle axes. GPS x and y refer to the antenna. Set its forward offset relative to the vehicle origin in metres.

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
