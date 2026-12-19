# Carthing

Carthing overlays a route ribbon on forward-facing iPhone video. A Mac receives video, GPS and motion over USB, plans a route locally and renders the preview. You can also replay a planned route or reconstruct the path the car actually took.

**This is a research prototype.** The ribbon can appear over vehicles or in the wrong lane. Set up while parked and have a passenger observe controlled tests. Do not rely on it for driving.

## Set up on macOS

Run the commands from the repository root. The Python tools have been tested with Python 3.13. USB streaming uses `iproxy` from libusbmuxd. Video replay requires FFmpeg with libx264.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
brew install libusbmuxd ffmpeg
```

- For phone capture, [install Carthing GPS](ios/README.md#install-carthing-gps) from the included Xcode project.
- For live guidance and new plans, [build Valhalla tiles](#build-routing-tiles) for your region.
- For automatic camera calibration, pavement masks, lane demos and RibbonNet, supply the HUST YOLOP model at `rendering/yolop-640-640.onnx`. Without these weights the basic preview uses the original default geometry and prints a warning.
- For the neural preview, [train a RibbonNet checkpoint](nn/README.md#train-and-compare) first.

## Project layout

| Directory | Contents |
| --- | --- |
| [captures/](captures/) | Phone recorder, JPEG collector, route checks and cleanup tools |
| [ios/](ios/) | SwiftUI app, Xcode project and [USB instructions](ios/README.md) |
| [rendering/](rendering/) | Route planning, live preview, lane detection, replay and scoring |
| [nn/](nn/) | RibbonNet training, inference and comparison tools |

### Local data

The repository excludes recordings, model weights and map data. Keep private files in the following directories. Git ignores everything under `captures/` except its top-level Python files.

| Local directory | Contents |
| --- | --- |
| `captures/drives/` | Video, timestamps, GPS, motion, route selections and optional GPX tracks |
| `captures/frames/` | JPEG-only sessions from the frame collector |
| `captures/labels/` | Reference road and lane masks |
| `captures/predictions/` | Rendered video, masks, cached features, reports and checkpoints |
| `maps/` | OpenStreetMap downloads and local routing tiles |

New recordings start in `captures/drives/unseen_data/` with a local timestamp such as `drive_2026-01-02_15-04-05`. A successful RibbonNet training run moves the drives supplied to `--train` into `captures/drives/trained/`. This records past training use across runs. Validation, testing, feature extraction and replay leave the folders in place. A drive in `unseen_data` may already have been evaluated.

Use the drive folder name alone for replay and routing. Both groups and legacy flat recordings are searched in timestamp order. For renamed drives, keep the local `captures/drives/drive_ids.csv` with the recordings. It maps readable names to the original IDs used by checkpoints and prediction folders.

Derived files can contain locations or camera images. If you choose a custom output path, check it with `git check-ignore -v PATH` before staging changes.

## Build routing tiles

Download an OpenStreetMap `.osm.pbf` extract for your region from [Geofabrik](https://download.geofabrik.de/). Save it under `maps/` as `region.osm.pbf`, then run the build once.

```sh
.venv/bin/python -m pip install -r rendering/requirements-routing.txt
.venv/bin/python rendering/osm_route.py build maps/region.osm.pbf
```

The default output is `maps/tiles/`. The build requires a new directory. To keep multiple regions, put `--tiles maps/another-region` before `build` and `plan`, and pass the same option to `live_navigation.py`.

### Routes across state lines

The local graph needs roads for the whole trip. For trips between Maryland and Northern Virginia, include DC as well. To rebuild this regional graph, download the same date's [Geofabrik US extracts](https://download.geofabrik.de/north-america/us.html) into `maps/` using the filenames below. Merge the extracts before building so border roads connect in a single graph. The merge uses [Osmium](https://osmcode.org/osmium-tool/).

```sh
osmium merge maps/maryland-latest.osm.pbf maps/district-of-columbia-latest.osm.pbf \
  maps/virginia-latest.osm.pbf -o maps/regional.osm.pbf
.venv/bin/python rendering/osm_route.py --tiles maps/regional-tiles build maps/regional.osm.pbf
.venv/bin/python rendering/live_navigation.py --tiles maps/regional-tiles --record
```

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the ODbL.

## Live USB preview

While parked, connect the iPhone with a data cable. In Carthing GPS, select **USB** and tap **Start streaming**. Keep the app open. On the Mac run this from the project root.

```sh
.venv/bin/python rendering/live_navigation.py
```

Tap **Plan a route**, search for a place, select it and tap **Use this route**. You can do this before or after connecting. The iPhone sends the selected destination to the Mac, which calculates a route from the current GPS position using local Valhalla tiles. The Apple Maps route and its alternatives remain on the phone.

- The preview follows rotation. Mount the rear camera facing forward in landscape. The first ribbon requires a reliable course (speed at least 2.5 m/s and course accuracy within 30°). After that, progress holds while stopped. Weak GPS, stale motion or a poor match can hide the ribbon.
- **Route ready** means the Mac has a plan and is waiting for a reliable direction of travel. **No route** means the Mac could not calculate a usable plan. It rejects a route when either endpoint is more than 300 m from the requested position. Check local map coverage or select a nearby road entrance for a large site. The Mac keeps the destination and retries with fresh GPS. Selecting a new destination bypasses the wait. Recordings retain the failure reason in `observations.jsonl` under `match.route_error`.
- **Multi-lane road** means the car is outside the usual GPS tolerance but the closest mapped road, heading and travel distance still agree with the plan. The Mac checks nearby roads in the local tiles before allowing extra distance from the centerline. It shows up to 25 m of the road ahead from the car's position. This does not identify the lane or recommend a lane change. A nearby competing road, ramp or planned split can prevent this extension.
- The Mac automatically checks for a new route to the same destination after three unmatched, recent GPS fixes while moving. It uses the current course and switches only if the new route fits the latest position and heading better. A 15-second cooldown limits repeat requests. The ribbon stays hidden during an uncertain match. Parallel roads and wide highways can still confuse the matcher. **View or change route** followed by **Use this route** requests a fresh plan manually. **Clear route** removes the ribbon and cancels pending work.
- The iPhone app shows the Mac's OpenStreetMap route in the streaming view, including reroutes. The route picker still shows Apple alternatives.
- The default preview processes the latest video frame with the planned path and recent lane paint. Use `--geometry-only` to skip lane alignment. Automatic calibration still uses YOLOP to identify pavement for tracking.
- Press **Q** or **Esc** in the window, or Ctrl+C in Terminal, then tap **Stop streaming**. A disconnect ends the preview. Restart the command to reconnect. Without `--record`, preview writes no recordings or route files.

### Automatic camera calibration

With the YOLOP weights installed, the Mac starts [automatic calibration](rendering/auto_calibration.py) on each USB preview or recording, including `--neural`. Use the current Carthing GPS app. Mount the phone firmly in landscape with the rear camera facing forward. Select a destination while parked if you want guidance. Calibration also works without a plan.

- **Calibrating 0/20s** counts suitable driving time using the phone’s exposure clock. The ribbon stays hidden during setup. Look for the reason next to the counter when it pauses. Stops, sharp turns, uncertain speed, stale sensors and unusable pavement tracks do not earn time. Separate good stretches accumulate. If the display says **Waiting for lens data**, check that the current iPhone build is streaming.
- **Checking consistency** can extend setup beyond 20 seconds. The estimator needs recent GPS speed of at least 4 m/s, stable motion, a matching lens packet and clear ground features. It samples short, mostly straight intervals about every 0.4 s. A single background worker masks vehicles, tracks pavement and uses the gyroscope to separate camera rotation from travel. The Mac checks the estimated height, pitch, yaw and roll against additional observations before use.
- **Auto calibrated** means the live renderer uses the estimated mount with each frame’s lens values. A route match is still required for a ribbon. Route changes keep the calibration. Large phone rotations, orientation changes, long frame gaps or repeated conflicting estimates restart setup. Restart the preview if you move the phone to another mount. Slow changes can be hard to detect.
- Use `--mount PATH` to supply a [fixed camera](#replay-the-driven-path), or `--no-auto-calibration` for the previous preview behavior. Neither option runs the automatic fit. The automatic estimate assumes locally flat pavement. It does not measure the phone’s offset from the center of the car or establish absolute lane accuracy.

### Record during live preview

```sh
.venv/bin/python rendering/live_navigation.py --record
```

This single command uses the existing USB connection. Close any previous preview or recorder first. Recording starts at the first landscape frame, even while waiting for GPS or a route. Look for **REC** in the window and the new `captures/drives/unseen_data/drive_*/` path in Terminal. Keep the phone in landscape. Rotating to portrait during recording ends the drive to preserve fixed video dimensions. Wait for the encoders to close before opening the files.

- `video.mp4` contains the camera footage without overlays. `preview.mp4` contains the corresponding ribbon and status display. Both share the same frame indices and nominal 30 fps. The window can skip frames independently.
- `timestamps.csv`, `gps.csv` and `imu.csv` use the recorder's existing clock and column formats. The IMU file starts with the first motion sample. Use the timestamps for actual frame intervals.
- `camera.json` records image dimensions, the mount and preview settings. Each row of `observations.jsonl` records the route match, mapped lanes, paint evidence and ribbon visibility for one frame. Lens intrinsics are included when the phone supplies a matching frame sequence and timestamp. When `auto_calibration` is enabled, each observation also records calibration progress, pause reason, check error and the mount when ready. The mount in `camera.json` is the starting geometry. Keep both files with the private recording.
- `route.json` contains the first successful local OpenStreetMap route. Later plans use `route_2.json`, `route_3.json` and so on. `routes.csv` records the first frame and phone uptime for each change. An empty filename means no plan was active. Without a successful plan there is no route JSON.
- The recorder saves automatic route changes as new revisions with `properties.rerouted` set to true. Planned replay follows `routes.csv` by default. An explicit `--route` overrides the timeline. Use `preview.mp4` to see the original live rendering.

## Experimental neural preview

With the YOLOP weights and a [trained RibbonNet checkpoint](nn/README.md), use the same USB workflow and add `--neural`. Omit `--record` to preview without saving.

```sh
.venv/bin/python rendering/live_navigation.py --neural --record
```

The status bar shows **NN TEST** when inference is active. The model rotates short segments of the planned route and projects up to 75 m ahead. Camera field of view, the flat-road assumption and the length of the available plan still limit visibility. If the detector is warming up or its output is over half a second old, the display falls back to geometry for up to 45 m. The short multi-lane preview skips learned heading corrections and keeps vehicle masking when available. Unmatched routes and stale motion still suppress the ribbon.

## Record

Start streaming in Carthing GPS in landscape with the rear camera facing forward. Run this command and stop it with Ctrl+C. Each recording gets its own folder.

```sh
.venv/bin/python captures/record_drive.py --usb
```

Use `--duration 10` for a short capture. The GPS, motion and route checks still run through `captures/record_drive.py`. To collect separate JPEG samples with a Mac camera, use `captures/collect_frames.py`.

## Replay a planned route

For a drive recorded with a plan, replay the latest recording or add its folder name as the first argument. Use `--all` when every recording has a plan.

```sh
.venv/bin/python rendering/replay_planned.py --geometry-only
.venv/bin/python rendering/replay_planned.py
```

Each drive gets `planned_geometry.mp4` (phone sensors and map alone) or `planned.mp4` (also clips to YOLOP pavement and aligns with paint on straights). The matching CSV records status, distance along the plan, GPS distance to the matched road segment, heading and whether a ribbon was drawn. Coverage measures how often an overlay appeared. It cannot establish lane accuracy.

Planned replay checks nearby roads with the local Valhalla tiles, just like live preview. Use `--tiles PATH` for another region. The CSV marks short multi-lane previews with `wide_match=1`. Missing tiles or unavailable lane data leave the usual distance threshold in effect. Training and neural comparison continue to use the stricter matches for their labels and scores.

### Make a new plan

[Valhalla](https://pypi.org/project/pyvalhalla/) calculates a driving route locally using the [routing tiles](#build-routing-tiles). Replace the placeholders with coordinates inside your map region in **latitude longitude** order. Repeat `--via LAT LON` before `--end` for intermediate stops. GeoJSON stores coordinates in **longitude, latitude** order.

```sh
.venv/bin/python rendering/osm_route.py plan \
  --start START_LAT START_LON --end END_LAT END_LON \
  --output captures/predictions/trip.geojson

# Keep the plan with a new recording, then render the latest drive.
.venv/bin/python captures/record_drive.py --usb --route captures/predictions/trip.geojson
.venv/bin/python rendering/replay_planned.py --geometry-only
```

For an existing recording, replace `--start LAT LON` with `--from-drive DRIVE_NAME` to use the first GPS fix. Pass the resulting file with `replay_planned.py DRIVE_NAME --route captures/predictions/trip.geojson`. This overrides the recorded route and uses a separate output name. Keep retrospective plans separate from evaluations of routes chosen before driving.

By default, replay follows the changes in `routes.csv`. If that file is missing, it checks the capture's `route.json`, then `captures/predictions/DRIVE_NAME/planned_route.geojson`. It accepts a GeoJSON LineString or a single Feature containing one. It never substitutes `recorded_track.gpx`.

### How the planned replay works

At each frame the renderer checks both the phone measurement timestamp and the Mac receipt timestamp. It uses GPS course to initialize heading, gyro rotation between fixes, and speed and acceleration to estimate progress. Position, direction and previous progress select the road segment. The next 45 metres come from the fixed plan. Corners are rounded and the path is projected through the estimated camera mount. For automatic recordings, planned replay checks the frame number, sequence and uptime before using each saved pose and lens. It withholds the ribbon on uncalibrated frames. An explicit `--mount` overrides this behavior. Optional visual corrections use only current and earlier frames. Use `--mount` for the same geometry settings as the driven replay below.

This is a recorded simulation. It waits for a reliable initial course, holds progress at stops and suppresses guidance on stale sensors or a poor match. Replay follows saved route changes without generating new routes. Road centerlines, GPS drift, hills and approximate camera calibration can place the ribbon in the wrong lane. Use it to review recordings only.

## Replay the driven path

```sh
# Latest iPhone recording
.venv/bin/python rendering/replay_navigation.py

# Illustrative interval in seconds. Replace DRIVE_NAME with a folder name.
.venv/bin/python rendering/replay_navigation.py DRIVE_NAME --start 10 --end 30

# Every compatible recording
.venv/bin/python rendering/replay_navigation.py --all
```

Open `captures/predictions/<drive name>/replay.mp4`. Time ranges produce separate files such as `replay_10-30s.mp4`. Repeating a render replaces the matching output only after encoding succeeds. Camera-only and Mac camera recordings lack the phone frame clock required by this replay.

The renderer reads `gps.csv`, `imu.csv`, `timestamps.csv` and `video.mp4`. When present, `recorded_track.gpx` must match the timestamps and coordinates in GPS. New drives work directly from the CSV without a GPX export. Recorded positions stay separate from any planned route.

- Frames and motion share the phone uptime clock. GPS uses the corresponding phone Unix time. MP4 playback uses the source nominal frame rate.
- GPS displacement establishes global heading. Rotation about the gravity axis and GPS speed reconstruct movement between fixes. Distance-based smoothing corrects positional drift and keeps the preview stable at stops.
- The ribbon samples up to 45 metres of future travel and projects it onto an estimated flat road. It can bend before the vehicle starts turning. It disappears where travel appears reversed or too little forward path remains.
- On straight stretches, the renderer looks for painted boundaries on both sides every five frames. It smooths the estimated lane center at two distances to adjust the ribbon's angle and horizontal position. This correction fades out when markings become unreliable, the car slows, or the next 24 metres of travel include a turn.
- YOLOP estimates visible road every nine frames. Masks are interpolated and cached in the drive's predictions folder. `--stride 1` runs inference on every frame. `--no-mask` skips both lane alignment and road masking to show the raw projection.

This is an offline reconstruction using future data. It cannot predict route choice or validate live driving guidance. The camera mount is approximate. Hills, GPS drift, cross traffic and segmentation errors can shift or clip the band. The mask does not identify the correct lane.

The renderer estimates the delay in reported GPS speed by comparing speed changes with integrated phone acceleration. It shifts only the speed samples when there is enough evidence. The position, camera and gyro clocks stay unchanged.

The base pitch comes from median phone gravity. The renderer applies bounded pitch and roll corrections from the smoothed IMU measurements. A comparison with the next 20 metres of travel reduces the influence of road grade. This is an estimate and can still miss the exit on a hill or at a divided road. To adjust the mount, pass `--mount path/to/mount.json` with any of the following parameters. Angles are in degrees and positive yaw points the camera left relative to the car.

```json
{
  "height_m": 1.35,
  "horizontal_fov_deg": 72,
  "yaw_left_deg": 5,
  "pitch_up_deg": 1.5,
  "roll_deg": 0
}
```

## Other tools

- `rendering/score_drives.py` reads JPEG sessions, checks optional binary masks in `captures/labels/<drive name>/{road,lanes}/` and saves predictions. `rendering/preview_navigation.py` uses those predictions for the original straight-ahead demonstration.
- `captures/clear_xy.py` lists JPEG sessions. Add `--drives` to list full recordings instead. `--drive NAME` or `--all` requires typing `DELETE` to permanently remove selected sessions. Neither mode removes predictions, which may contain private video or locations.

## Tests

Install `nn/requirements.txt` to include the PyTorch tests. The suites use synthetic inputs and temporary directories, apart from one [optional check against local recordings](nn/README.md#prepare-and-review-training-targets).

```sh
.venv/bin/python -m unittest discover -s captures
.venv/bin/python -m unittest discover -s rendering
.venv/bin/python -m unittest discover -s nn -t .
```

## Committing changes

1. Run `git status --short --branch`, `git diff` and `git diff --cached`. Inspect new files separately. Group one change with its tests and documentation, leaving unrelated edits out of the commit.
2. Keep [recordings and generated files](#project-layout) local. Under `captures/`, stage only top-level Python tools and tests. Check for real drive IDs, coordinates, credentials and private notes in the diff. Use `git check-ignore -v PATH` to check where a new export is ignored.
3. Run the relevant [tests](#tests) from the repository root. Run all three suites for changes shared across capture, rendering and training. For iOS changes, also build the CarthingGPS scheme in Xcode for an iOS simulator.
4. Stage named files with `git add -- PATH...` or select individual changes with `git add -p -- PATH`. Review `git diff --cached --stat` and `git diff --cached`, then run `git diff --cached --check` for whitespace errors.
5. Commit with a short imperative subject such as `git commit -m "Reject stale camera metadata during replay"`. Confirm the result with `git log -1 --oneline` and `git status --short --branch`. Pushing is a separate step.
