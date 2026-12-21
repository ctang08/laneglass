"""Generate offline, route-independent iPhone reference paths from later camera poses."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.shared.cameras import calibrated_cameras, frame_cameras
from nn.shared.prepare_drive import build_samples
from nn.shared.road_graph import DISTANCES
from nn.shared.vision import STRIDE, cache_path
from drive_paths import PREDICTIONS, drive_folders, drive_id, resolve_drive
from odometry import MAX_FRAMES, MAX_TRAVEL, breaks, fuse, ground_matrix, local, measure
from ribbon012 import HEIGHT, WIDTH
from trajectory import Trajectory

OLRA = np.arange(2, 61, 2)
MIN_SUPPORT = 0.5


def trace(track, supported, frames, stations):
    """Map points on future segments back to each current pose, without extrapolation."""
    s = track.distance
    query = s[frames, None] + stations
    end = np.searchsorted(s, query, side="left")
    inside = end < len(s)
    end = np.minimum(end, len(s) - 1)
    start = end - 1
    section = np.r_[0, np.cumsum(breaks(track))]
    valid = inside & track.valid[frames, None] & (section[frames, None] == section[end])
    alpha = np.divide(
        query - s[start], s[end] - s[start], out=np.zeros_like(query, dtype=float), where=valid
    )
    world = track.xy[start] + alpha[..., None] * (track.xy[end] - track.xy[start])
    xy = local(world - track.xy[frames, None], track.heading[frames, None])
    meters = supported[start] + alpha * (supported[end] - supported[start])
    fraction = np.clip((meters - supported[frames, None]) / stations, 0, 1)
    return dict(
        frame=frames,
        seconds=track.time[frames],
        stations_m=stations,
        right_forward_m=np.where(valid[..., None], xy, np.nan).astype("f4"),
        future_frame=np.where(valid, end, -1).astype("i4"),
        fraction=np.where(valid, alpha, np.nan).astype("f4"),
        vo_fraction=np.where(valid, fraction, 0).astype("f4"),
        valid=valid,
    )


def project(labels, matrices, shape):
    """Only the current frame's extrinsics and lens enter this projection."""
    h = matrices[labels["frame"]]
    points = labels["right_forward_m"]
    projected = points @ h[:, :, :2].transpose(0, 2, 1) + h[:, None, :, 2]
    depth = projected[..., 2]
    uv = projected[..., :2] / np.maximum(depth[..., None], 1e-6)
    inside = labels["valid"] & (depth > 1) & (uv >= 0).all(2) & (uv < shape[::-1]).all(2)
    labels.update(uv=np.where(inside[..., None], uv, np.nan).astype("f4"), in_frame=inside)


def cameras(drive, track, shape):
    path = PREDICTIONS / "ipm_calibration" / drive_id(drive) / "calibration.json"
    stream = calibrated_cameras if path.is_file() else frame_cameras
    matrices, sources, measured = [], set(), 0
    for i, t, camera, source, lens, *_ in stream(drive, range(len(track.time)), shape):
        if i != len(matrices) or abs(t - track.time[i]) > 1e-5:
            raise ValueError("Camera calibration does not match the video clock")
        sources.add(source)
        measured += int(lens is not None)
        matrices.append(ground_matrix(camera, shape, lens))
    return np.asarray(matrices), sorted(sources), measured


def masks(drive, count):
    path = cache_path(drive)
    if not path.is_file():
        raise ValueError("Missing vehicle and pavement cache. Run nn.shared.vision first.")
    n = len(range(0, count, STRIDE))
    with np.load(path, allow_pickle=False) as data:
        images, packed = data["images"], data["masks"]
    if images.shape != (n, 4, 54, 96) or packed.shape != (n, HEIGHT, WIDTH // 8):
        raise ValueError("Video length and vision cache disagree")
    return pavement_mask(images), np.unpackbits(packed, axis=2).view(bool)


def pavement_mask(images):
    """Select likely road features outside dilated vehicle boxes."""
    pavement = (images[:, 1] > 100) | (images[:, 2] > 64)
    cars = np.stack([cv2.dilate(im, np.ones((3, 3), np.uint8)) for im in images[:, 3]])
    return (pavement & (cars < 30)).astype("u1")


def plan_source(drive):
    if (drive / "routes.csv").is_file():
        with (drive / "routes.csv").open(newline="") as stream:
            return "recorded" if any(row["route_file"] for row in csv.DictReader(stream)) else None
    if (drive / "route.json").is_file():
        return "recorded"
    if (PREDICTIONS / drive_id(drive) / "planned_route.geojson").is_file():
        return "retrospective"
    return None


def screen(labels, vehicles, shape, eligible):
    uv = np.where(labels["in_frame"][..., None], labels["uv"], 0)
    grid = np.minimum((uv * [WIDTH, HEIGHT] / shape[::-1]).astype(int), [WIDTH - 1, HEIGHT - 1])
    row = np.arange(len(grid))[:, None]
    hidden = labels["in_frame"] & vehicles[row, grid[..., 1], grid[..., 0]]
    valid = eligible & labels["in_frame"] & ~hidden & (labels["vo_fraction"] >= MIN_SUPPORT)
    labels.update(
        route_eligible=eligible,
        vehicle_masked=hidden,
        target_valid=valid,
        target=np.where(valid[..., None], grid, -1).astype("i2"),
    )


def generate(drive, folder):
    base = Trajectory.load(drive)
    n = len(base.time)
    video = cv2.VideoCapture(str(drive / "video.mp4"))
    try:
        if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
            raise ValueError("Video length and timestamps disagree")
        shape = tuple(
            int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        road, vehicles = masks(drive, n)
        matrices, sources, measured = cameras(drive, base, shape)
        edges = measure(video, base, shape, matrices, road, STRIDE)
    finally:
        video.release()
    track, supported = fuse(base, edges)
    folder.mkdir()
    np.savez_compressed(folder / "odometry.npz", **vars(edges))
    np.savez_compressed(
        folder / "poses.npz",
        seconds=track.time,
        heading=track.heading,
        xy=track.xy,
        distance=track.distance,
        valid=track.valid,
        visual_distance=supported,
        camera=matrices,
        shape=shape,
    )
    labels = trace(track, supported, np.arange(n), OLRA)
    project(labels, matrices, shape)
    np.savez_compressed(folder / "future.npz", **labels)
    stats = dict(
        frames=n,
        calibration=sources,
        intrinsics_frames=measured,
        future_frames=int(labels["valid"].any(1).sum()),
        future_points=int(labels["valid"].sum()),
        distance_m=float(track.distance[-1]),
        vo_m=float(supported[-1]),
    )
    # Only now read route data, for a separate, conservative supervision mask.
    rows = np.arange(0, n, STRIDE)
    ribbon = trace(track, supported, rows, DISTANCES)
    project(ribbon, matrices, shape)
    source = plan_source(drive)
    eligible = np.zeros_like(ribbon["valid"])
    if source:
        data, _, _ = build_samples(drive, perception=False, label_track=track)
        if not np.array_equal(data["frame"], rows):
            raise ValueError("Route replay and reference frames disagree")
        eligible = data["label_route_valid"]
        ribbon.update(revision=data["revision"], review_excluded=data["review_excluded"])
    screen(ribbon, vehicles, shape, eligible)
    np.savez_compressed(folder / "ribbon.npz", **ribbon)
    return stats | dict(
        plan=source,
        target_views=int(ribbon["target_valid"].any(1).sum()),
        target_points=int(ribbon["target_valid"].sum()),
    )


def process(drive, folder):
    cv2.setNumThreads(1)
    try:
        return generate(drive, folder)
    except (ValueError, OSError, cv2.error) as exc:
        return {"skip": str(exc)}


def run(drives, output, jobs=1):
    ids = [drive_id(d) for d in drives]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected one or more distinct recordings")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        version="Ribbon 0.12",
        type="offline weak labels",
        minimum_vo_fraction=MIN_SUPPORT,
        maximum_frame_step=MAX_FRAMES,
        maximum_step_m=MAX_TRAVEL,
        recordings=[],
    )
    for drive, name in zip(drives, ids):
        split = next(
            (s for s in ("test", "validation") if drive.name.endswith("_" + s)), "unreserved"
        )
        report["recordings"].append(dict(drive=name, split=split))

    def save(k, result):
        row = report["recordings"][k]
        row.update(result)
        (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Clip", k + 1, row["split"], row.get("skip", row.get("future_points")), flush=True)

    if jobs == 1:
        for i, drive in enumerate(drives):
            save(i, process(drive, output / ids[i]))
    else:

        def size(i):
            video = drives[i] / "video.mp4"
            return video.stat().st_size if video.exists() else 0

        order = sorted(range(len(ids)), key=size, reverse=True)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tasks = {pool.submit(process, drives[i], output / ids[i]): i for i in order}
            for task in as_completed(tasks):
                save(tasks[task], task.result())
    if not any("future_points" in row for row in report["recordings"]):
        raise SystemExit("No labels generated. See manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--all", action="store_true")
    source.add_argument("--drive", action="append", help="recording name, repeatable")
    parser.add_argument("--output", type=Path, required=True, help="new local run directory")
    parser.add_argument("--jobs", type=int, default=1, help="parallel recordings")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(
        drive_folders() if args.all else [resolve_drive(d) for d in args.drive],
        args.output,
        args.jobs,
    )
