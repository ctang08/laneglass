"""Replay recorded plan changes or one explicit plan with sensors available by each frame."""

import argparse
import csv
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from drive_paths import PREDICTIONS, drive_id, replay_drives
from lane_guidance import PaintTracker, lane_context, limit_branch
from osm_route import DEFAULT_TILES, LaneLookup
from planned_route import Navigator, PlannedRoute
from replay_masks import road_masks
from replay_navigation import Camera, draw, encoder
from trajectory import read_columns


def frames(drive, nav):
    """Advance on phone measurement time AND Mac availability, never interpolating future fixes."""
    ids, receipt, up, unix = read_columns(
        drive / "timestamps.csv", ["frame", "elapsed_ns", "uptime_ns", "phone_unix_ns"]
    )
    gps = read_columns(
        drive / "gps.csv",
        [
            "elapsed_ns",
            "timestamp_ms",
            "latitude",
            "longitude",
            "speed_m_s",
            "course_deg",
            "horizontal_accuracy_m",
            "course_accuracy_deg",
        ],
    ).T
    imu = read_columns(
        drive / "imu.csv",
        [
            "elapsed_ns",
            "uptime_ns",
            "accel_z_m_s2",
            "gyro_x_rad_s",
            "gyro_y_rad_s",
            "gyro_z_rad_s",
            "gravity_x_m_s2",
            "gravity_y_m_s2",
            "gravity_z_m_s2",
        ],
    ).T
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Frame numbers must start at zero and increase by one")
    for clock in (receipt, up, unix, gps[:, 1], imu[:, 1]):
        if not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError("Missing or non-increasing sensor clock")
    g = m = 0
    for i, t in enumerate((up - up[0]) / 1e9):
        while True:
            have_gps = g < len(gps) and gps[g, 0] <= receipt[i] and gps[g, 1] * 1e6 <= unix[i]
            have_imu = m < len(imu) and imu[m, 0] <= receipt[i] and imu[m, 1] <= up[i]
            if not (have_gps or have_imu):
                break
            tg = t + (gps[g, 1] * 1e6 - unix[i]) / 1e9 if have_gps else math.inf
            tm = (imu[m, 1] - up[0]) / 1e9 if have_imu else math.inf
            if tg <= tm:
                nav.fix(tg, *gps[g, 2:])
                g += 1
            else:
                row = imu[m]
                gravity = row[6:9]
                rate = row[3:6] @ gravity / max(np.linalg.norm(gravity), 1.0)
                if not (math.isfinite(rate) and math.isfinite(row[2])):
                    raise ValueError("Invalid motion sample")
                nav.motion(tm, rate, row[2], gravity[2])
                m += 1
        yield i, t


def recorded_routes(drive, load):
    """Use the first video frame of each plan, including clears and reroutes."""
    with (drive / "routes.csv").open(newline="") as stream:
        return {
            int(row["frame"]): load(drive, row["route_file"]) if row["route_file"] else None
            for row in csv.DictReader(stream)
        }


def recorded_cameras(drive, camera, size, count, override=False):
    """Stream the exact live pose or withhold drawing during automatic setup."""
    setup = drive / "camera.json"
    info = json.loads(setup.read_text()) if not override and setup.exists() else {}
    if not info.get("auto_calibration"):
        for _ in range(count):
            yield camera, None
        return
    if (info["width"], info["height"]) != size:
        raise ValueError("Camera dimensions disagree with video")
    with (drive / "timestamps.csv").open(newline="") as stamps, (
        drive / "observations.jsonl"
    ).open() as log:
        rows = csv.DictReader(stamps)
        for i in range(count):
            stamp = next(rows, None)
            row = json.loads(log.readline())
            if not stamp or row["frame"] != i or any(
                row[k] != int(stamp[k]) for k in ("frame", "sequence", "uptime_ns")
            ):
                raise ValueError(f"Camera observation out of sync at frame {i}")
            calibration = row["calibration"]
            if calibration["state"] == "ready":
                yield Camera(**calibration["mount"]), row["lens"]["intrinsics_px"]
            else:
                yield None, None


def label(image, status):
    text = "OSM  /  PLANNED REPLAY"
    if status != "matched":
        text += "  /  " + status.upper()
    for value, pos, size in [
        (text, (18, 32), 0.58),
        ("(c) OpenStreetMap contributors", (18, image.shape[0] - 16), 0.46),
    ]:
        for thickness, shade in ((4, 15), (1, 255)):
            cv2.putText(
                image,
                value,
                pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                size,
                (shade, shade, shade),
                thickness,
                cv2.LINE_AA,
            )


def replay(drive, args):
    folder = PREDICTIONS / drive_id(drive)
    folder.mkdir(parents=True, exist_ok=True)
    if not args.route and (drive / "routes.csv").exists():
        plans = recorded_routes(drive, lambda root, name: PlannedRoute.load(root / name))
    else:
        path = args.route or drive / "route.json"
        if not args.route and not path.exists():
            path = folder / "planned_route.geojson"
        plans = {0: PlannedRoute.load(path)}
    nav = Navigator(lane_lookup=LaneLookup(args.tiles))
    camera = Camera(**(json.loads(args.mount.read_text()) if args.mount else {}))
    paint = PaintTracker()
    video = drive / "video.mp4"
    reader = cv2.VideoCapture(str(video))
    name = "planned" if not args.geometry_only else "planned_geometry"
    if args.route:
        name += "_" + path.stem
    counts = Counter()
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        size = (
            int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if not reader.isOpened() or fps <= 0 or size[0] < size[1]:
            raise ValueError(f"Expected landscape footage at {video}")
        masks = None if args.geometry_only else road_masks(video, count, folder, args.stride)
        print(f"{drive.name} | {sum(p is not None for p in plans.values())} plans", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            report = Path(tmp) / (name + ".csv")
            output = folder / (name + ".mp4")
            with report.open("w", newline="") as log, encoder(output, fps, size) as stream:
                rows = csv.writer(log)
                rows.writerow(
                    [
                        "frame",
                        "seconds",
                        "status",
                        "progress_m",
                        "map_distance_m",
                        "heading_deg",
                        "drawn",
                        "wide_match",
                    ]
                )
                cameras = recorded_cameras(drive, camera, size, count, args.mount is not None)
                for (i, t), (pose, lens) in zip(frames(drive, nav), cameras, strict=True):
                    if i in plans:
                        nav.set_route(plans[i])
                        paint = PaintTracker()
                    ok, image = reader.read()
                    if not ok:
                        raise ValueError(f"Missing frame {i}")
                    ahead = nav.ahead(t)
                    mask = alignment = None
                    if masks:
                        # Use only past/current mask samples, never the next keyframe.
                        mask = masks.at(i - i % args.stride)
                        context = lane_context(nav, t)
                        alignment = paint.update(i, image, ahead, nav.speed, context, t)
                        ahead = limit_branch(ahead, context, paint.estimate)
                    drawn = pose is not None and draw(
                        image, pose, ahead, nav.progress, mask, alignment, intrinsics_px=lens
                    )
                    status = nav.status(t)
                    if status == "matched" and not drawn:
                        status = "calibrating" if pose is None else "out of view"
                    counts[status] += 1
                    label(image, status)
                    stream.write(memoryview(image))
                    rows.writerow(
                        [
                            i,
                            round(t, 4),
                            status,
                            nav.progress,
                            nav.separation,
                            None if nav.heading is None else math.degrees(nav.heading) % 360,
                            int(drawn),
                            int(nav.wide_match and status == "matched"),
                        ]
                    )
                    if i % 1500 == 0:
                        print(f"Rendering {i+1}/{count}", flush=True)
                if i + 1 != count:
                    raise ValueError("Frame count differs from timestamps.csv")
            report.replace(folder / report.name)
        print(f"Saved {output} | {dict(counts)}", flush=True)
    finally:
        reader.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", nargs="?", help="capture name or directory (default latest)")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--route", type=Path, help="explicit GeoJSON LineString for one capture")
    parser.add_argument(
        "--geometry-only", action="store_true", help="disable YOLOP and paint alignment"
    )
    parser.add_argument("--stride", type=int, default=9)
    parser.add_argument("--mount", type=Path, help="JSON camera geometry")
    parser.add_argument("--tiles", type=Path, default=DEFAULT_TILES, help="local road lookup tiles")
    args = parser.parse_args()
    if args.stride < 1 or (args.all and (args.drive or args.route)):
        parser.error("Use a positive stride. --all requires per-drive plans.")
    drives = replay_drives(args.drive, all_drives=args.all)
    if not drives:
        parser.error("No iPhone captures found.")
    cv2.setNumThreads(1)
    for drive in drives:
        replay(drive, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error, KeyError) as error:
        raise SystemExit(f"Planned replay failed: {error}") from error
