# RibbonNet

RibbonNet adjusts short segments of the planned route using the camera, vehicle motion and nearby intersections. The [live preview](../README.md#experimental-neural-preview) uses it only when you pass `--neural`.

## Inputs and predictions

- A graph encoder aggregates the selected and alternative intersection arms and passes messages between adjacent five-metre segments. Valhalla supplies the maneuver type, side and chosen exit. A keep or merge label is a map instruction. The network has no lane-level merge or gap supervision.
- A convolutional encoder sees grayscale camera pixels plus pavement, lane paint and vehicle detections from the frozen YOLOP network. Separately, the renderer masks the ribbon inside detected vehicle boxes and uses optical flow between detections. Boxes can miss cars or cover extra pavement. There is no vehicle trajectory prediction.
- A GRU processes 1.2 seconds of yaw rate, forward acceleration and speed. The fused output is a bounded heading correction at each segment. The model has 14,457 trainable parameters. It uses only current or past observations in inference.

Neural mode also estimates camera pitch from the last 1.5 seconds of gravity readings. It applies 75% of the difference from the default pitch, capped at 5° in either direction. Road grades can bias this estimate. Providing a calibrated `--mount` disables automatic pitch adjustment in the live preview.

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
