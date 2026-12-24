# Ribbon

[Ribbon 0.12](0.12/README.md) reconstructs offline reference paths from video, GPS and IMU on [iPhone](0.12/README.md#iphone-reference-paths) and [Bench2Drive Mini](0.12/README.md#bench2drive-mini-reference-paths). The [DINOv2 pipeline](0.12/README.md#dinov2-with-gps-and-imu) projects the plan from GPS and IMU pose alone. Route queries attend to frozen image features through [cross-attention](0.12/ribbon012.py). The older RGB checkpoint loader retains its paired-paint pose update. The [trainer](0.12/train.py) runs on Bench2Drive Mini. Live USB guidance is separate.

## Folder layout

Only the active version in `nn/0.12/` and its shared code in `nn/shared/` are published. The first RibbonNet remains under `nn/0.0/`. The original RGB experiment is now `nn/0.10/` (formerly 0.1) and lane-based pose correction is `nn/0.11/` (formerly 0.2). Saved runs and checkpoint tags keep their original names.

Local Ribbon trials live under their version folder. For example, `nn/0.14/` contains `0.14.0/`, `0.14.1_2s/` and `0.14.2_3s/`. Each variant keeps its own README, dependencies and `tests/`. Reserve `nn/models/<name>/` for helpers such as CondLaneNet and IPM.

## Setup

Start with the [macOS setup](../README.md#set-up-on-macos), using the project dependencies. Reconstructing motion from sensors and video requires YOLOP. [Exporting Mini ground-truth ribbons](0.12/README.md#bench2drive-mini-ground-truth-ribbons) and training on Mini can run without those weights. Run commands from the repository root. Install PyTorch and local routing support.

```sh
.venv/bin/python -m pip install -r nn/requirements.txt -r rendering/requirements-routing.txt
```

Follow the [Mini training instructions](0.12/README.md#training) to fit the lane detector and trajectory model. All run names must be unique within this version.

## Phone data utilities

These shared tools prepare local recordings independently of the Mini experiment. For phone masks, supply the YOLOP weights described in the [macOS setup](../README.md#set-up-on-macos). Use phone recordings with video, timestamps, GPS, motion and a plan. Reserve one folder ending in `_validation` and one ending in `_test`. Keep locations distinct between the groups. Prepare vehicle masks for the recordings using the same YOLOP weights that training will use.

```sh
.venv/bin/python -m nn.shared.vision
```

The cache uses every twelfth frame and stays under `captures/predictions/`. For legacy Valhalla plans that lack metadata, [build local tiles](../README.md#build-routing-tiles). Route reconstruction must match the saved vertices.

## Prepare and review training targets

Run `.venv/bin/python -m nn.shared.prepare_drive DRIVE_NAME` before fitting. The latest recording is the default. Inspect `captures/predictions/<drive_id>/coverage.json` and `samples.npz`. Rerun after changing a review. The trainer rebuilds labels with the same [sample builder](shared/prepare_drive.py) and reuses the cached camera features. It checks both replay and the synchronized live match when available. A wide or missing live match vetoes a replay match, even between sampled frames.

- `driven_xy` and `driven_valid` describe offline GPS and IMU estimates at 5 m steps through 75 m. On long recordings the gyro reference follows a slow estimate from nearby GPS displacements. The plan never enters that estimate.
- `route_target_valid` selects which driven points can supervise the active plan. `review_excluded` identifies the points removed by review after automatic screening. Both are label masks. The route graph, raw observations and driven trace stay separate.
- For a late match failure, add one JSON object per line in `captures/labels/<drive_id>/events.jsonl`. Use the original drive ID, the recorded revision and inclusive raw frame indices. The following example is illustrative.

```json
{"drive":"drive_example","revision":3,"start_frame":300,"end_frame":460,"intended_exit":"right","actual_exit":"left","exclude_from_frame":384}
```

The example suppresses route labels from frame 384 through 460. Earlier views on that revision keep only targets short of the distance reached at frame 384, even if the view predates frame 300. Omit `exclude_from_frame` for an observation with no masking effect. The entire event must fall within one revision. Split reviews at revision changes. Keep uncertain exits, occlusions and candidate polygons unscored.

Only independently verified occupied lanes go in `lanes.csv` beside the event log. The columns are `start_frame,end_frame,lane,count`, with one-based lanes from the left. Keep provisional rows in `lane_candidates.csv`. The trainer does not use these as route targets. Use reviewed drives for development and keep repeat visits together when choosing validation and test locations.
