"""Trace future positions into each Bench2Drive Mini frame using reported sensors and RGB."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.shared.road_graph import DISTANCES, sample
from nn.shared.vision import detector, extract
from mini import SHAPE, TOWNS, calibration, observation, plan, prepare, read_image, records
from odometry import Edges, MAX_FRAMES, MAX_TRAVEL, fuse, measure_frames
from phone_labels import OLRA, MIN_SUPPORT, pavement_mask, project, screen, trace
from pose import Tracker
from trajectory import Trajectory, integrate


def projection(camera):
    """Ground-plane right/forward coordinates to CARLA camera pixels including lever arm."""
    # Transform [right, forward, 1] into [forward, right, up] minus camera origin.
    points = np.column_stack(([0, 1, 0], [1, 0, 0], -camera.cam2ego[:3, 3]))
    local = camera.cam2ego[:3, :3].T @ points
    return camera.intrinsic @ np.stack((local[1], -local[2], local[0]))


def sensor_track(readings):
    """Use the Mini GPS/IMU tracker without a plan or any lane-based corrections."""
    nav = Tracker(None)
    poses = np.array([nav.step(r, ()).navigation for r in readings])
    seconds = np.asarray([r.time for r in readings])
    speed = np.asarray([r.speed for r in readings])
    # Small negative speeds occur at rest. A reversing command alone is not motion.
    distance = integrate(seconds, np.where(speed > 0.05, speed, 0))
    # CARLA east/south to east/north, and clockwise from east to clockwise from north.
    xy = poses[:, :2] * [1, -1]
    heading = np.unwrap(poses[:, 2] + np.pi / 2)
    # Repeated GPS positions during a stop should not create extra travel.
    _, index, count = np.unique(distance, return_inverse=True, return_counts=True)
    mean = np.column_stack([np.bincount(index, weights=a) / count for a in xy.T])
    return Trajectory(seconds, heading, mean[index], distance, speed >= -0.1, 0.0)


def route_mask(route, track, ribbon):
    """Filter the reconstructed path against the offline plan only after tracing it."""
    result = np.zeros_like(ribbon["valid"])
    for i, (xy, h) in enumerate(zip(track.xy, track.heading)):
        _, path = route.local(np.array([xy[0], -xy[1], h - np.pi / 2]))
        error = np.linalg.norm(sample(path) - ribbon["right_forward_m"][i], axis=1)
        result[i] = ribbon["valid"][i] & (DISTANCES <= path[0][-1]) & (error <= 1.5)
    return result


def generate(clip, output, session):
    data = records(clip, sensors_only=True)
    frames = np.arange(len(data))
    shape = tuple(SHAPE)
    base = sensor_track([observation(r, i, 0.0) for i, r in enumerate(data)])
    matrices = np.array([projection(calibration(r["sensors"]["CAM_FRONT"])) for r in data])
    # Use the same frozen RGB masks as the phone generator. No simulator semantics.
    images, vehicles = zip(*(extract(session, read_image(clip, i)) for i in frames))
    edges = measure_frames(
        lambda prev, i: read_image(clip, i),
        base,
        shape,
        matrices,
        pavement_mask(np.stack(images)),
        stride=1,
    )
    track, supported = fuse(base, edges)
    baseline, empty = fuse(base, Edges.empty(edges.frame))
    output.mkdir()
    np.savez_compressed(output / "odometry.npz", **vars(edges))
    np.savez_compressed(
        output / "poses.npz",
        seconds=track.time,
        heading=track.heading,
        xy=track.xy,
        distance=track.distance,
        valid=track.valid,
        visual_distance=supported,
        camera=matrices,
        shape=shape,
    )
    for name, path, coverage in (("gps_imu", baseline, empty), ("future", track, supported)):
        future = trace(path, coverage, frames, OLRA)
        project(future, matrices, shape)
        np.savez_compressed(output / (name + ".npz"), **future)

    ribbon = trace(track, supported, frames, DISTANCES)
    project(ribbon, matrices, shape)
    eligible = route_mask(plan(data), track, ribbon)
    screen(ribbon, np.stack(vehicles).astype(bool), shape, eligible)
    np.savez_compressed(output / "ribbon.npz", **ribbon)
    return dict(
        frames=len(frames),
        future_frames=int(future["valid"].any(1).sum()),
        future_points=int(future["valid"].sum()),
        in_frame=int(future["in_frame"].sum()),
        target_views=int(ribbon["target_valid"].any(1).sum()),
        target_points=int(ribbon["target_valid"].sum()),
        distance_m=float(track.distance[-1]),
        vo_m=float(supported[-1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bench2drive_mini"))
    parser.add_argument("--download", action="store_true", help="fetch missing Mini archives")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clips = prepare(args.root, download=args.download)
    session = detector()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        version="Ribbon 0.12",
        source="Bench2Drive Mini",
        nominal_hz=10,
        minimum_vo_fraction=MIN_SUPPORT,
        maximum_frame_step=MAX_FRAMES,
        maximum_step_m=MAX_TRAVEL,
        recordings=[],
    )
    for split, towns in TOWNS.items():
        for town in towns:
            row = generate(clips[town], args.output / town, session)
            report["recordings"].append(dict(split=split, town=town, **row))
            (args.output / "manifest.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(
                split, town, row["frames"], row["future_points"], row["target_points"], flush=True
            )


if __name__ == "__main__":
    main()
