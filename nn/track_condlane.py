"""Replay a finite, causal track of CondLaneNet markings on the local road plane."""

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from drive_paths import resolve_drive
from lane_alignment import HEIGHT, WIDTH
from replay_planned import frames

from .compare_condlane import pair
from .ipm import lens_parameters
from .preview_ipm import frame_cameras
from .validate_ipm import ground_points, to_start

SHAPE = HEIGHT, WIDTH
STATIONS = np.array([8.0, 10.0, 12.0])
HORIZON = 25.0
MAX_AGE = 0.50


@dataclass
class Odometry:
    """Receive samples via replay_planned.frames with its receipt and measurement gates."""

    speed: float = 0.0
    distance: float = 0.0
    yaw: float = 0.0
    rate: float = 0.0
    last_fix: float = -np.inf
    last_motion: float = -np.inf
    last_break: float = -np.inf

    def fix(self, t, lat, lon, speed, course, accuracy, course_accuracy):
        if 0 < accuracy <= 15 and 0 <= speed < 80:
            self.last_fix = t
            self.speed = speed

    def motion(self, t, rate, accel, gravity_z):
        dt = t - self.last_motion
        if not 0 < dt <= 0.10:
            self.last_break = t
        else:
            v = max(0.0, self.speed + np.clip(accel, -6.0, 5.0) * dt)
            self.distance += (self.speed + v) * dt / 2
            self.speed = v
            self.yaw += (self.rate + rate) * dt / 2
        self.rate = rate
        self.last_motion = t

    def pose(self, t):
        # Extend just the last fraction of an IMU sample to camera exposure.
        age = t - self.last_motion
        if not 0 <= age <= 0.10 or not 0 <= t - self.last_fix <= 1.5:
            return None
        return self.distance + age * self.speed, self.yaw + age * self.rate


def advance(points, distance, yaw):
    """Inverse of validate_ipm.to_start, in (right, forward) metres. Right yaw positive."""
    offset = to_start(np.zeros((1, 2)), distance, yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    return (points - offset) @ np.array([[c, s], [-s, c]])


def road_curve(line, camera, lens):
    xy = np.asarray(line["xy"], dtype=float)
    # Discard the hood and never extend a curve beyond its measured points.
    xy = xy[(xy[:, 1] < 0.70 * HEIGHT) & (xy[:, 0] >= 0) & (xy[:, 0] < WIDTH)]
    points = ground_points(xy, camera, SHAPE, lens)[::-1]
    z = points[:, 1]
    points = points[(z > 0) & (z <= HORIZON) & np.isfinite(points).all(1)]
    return points


def image_curve(points, camera, lens):
    xy, depth, _ = camera.project(SHAPE, *points.T)
    if lens is not None:
        center = np.array([WIDTH / 2, HEIGHT / 2])
        xy = (xy - center) / lens_parameters(camera, SHAPE)[0] * lens[:2] + lens[2:]
    return xy[(depth > 0.1) & (xy[:, 1] < 0.70 * HEIGHT)]


def sample(points):
    """Return lateral positions only if the curve covers the entire test band."""
    if len(points) < 2 or np.any(np.diff(points[:, 1]) <= 0):
        return None
    x, z = points.T
    if z[0] > STATIONS[0] or z[-1] < STATIONS[-1]:
        return None
    return np.interp(STATIONS, z, x)


@dataclass
class Mark:
    points: np.ndarray
    time: float
    frame: int


class Tracker:
    """Initialize from the original CondLaneNet gate and update each side independently."""

    def __init__(self, *, warp=True, refresh=True):
        self.warp = warp
        self.refresh = refresh
        self.marks = [None, None]

    def width(self):
        """Apparent width at the nearest station, even for rejected pairs."""
        if any(m is None for m in self.marks):
            return None
        left, right = [sample(m.points) for m in self.marks]
        return float(right[0] - left[0])

    def update(self, frame, t, curves, indices, step):
        if step is None:
            self.marks = [None, None]
        samples = [sample(p) for p in curves]
        for k, old in enumerate(self.marks):
            if indices is not None:
                idx = indices[k]
                mark = Mark(curves[idx], t, frame) if samples[idx] is not None else None
            else:
                mark = None
                if old is not None and 0 < t - old.time <= MAX_AGE:
                    p = advance(old.points, *step) if self.warp else old.points
                    p = p[p[:, 1] > 0]
                    prior = sample(p)
                    if prior is not None:
                        mark = Mark(p, old.time, old.frame)
                        if self.refresh:
                            # A farther stripe cannot replace a missing divider by proximity
                            # to the camera alone. Require a unique match at all three depths.
                            matches = [
                                i
                                for i, x in enumerate(samples)
                                if x is not None and np.max(abs(x - prior)) <= 0.60
                            ]
                            if len(matches) == 1:
                                mark = Mark(curves[matches[0]], t, frame)
            self.marks[k] = mark
        if any(m is None for m in self.marks):
            return "missing"
        left, right = [sample(m.points) for m in self.marks]
        if not (left[0] < 0 < right[0]) or np.any(left >= right):
            return "crossing"
        # Keep tracking individual markings across a widening. Suppress the pair.
        if not 2.2 <= self.width() <= 5.0:
            return "width"
        if indices is not None:
            return "detected"
        if all(m.frame == frame for m in self.marks):
            return "rematched"
        return "carried"


VALID = {"detected", "rematched", "carried"}


def replay(drive, predictions, first, last):
    """One pass with identical observations for motion, no-motion and pair-only controls."""
    sensors = Odometry()
    trackers = {
        "motion": Tracker(),
        "hold": Tracker(warp=False),
        "coast": Tracker(refresh=False),
        "static": Tracker(warp=False, refresh=False),
    }
    previous = None
    with predictions.open() as stream:
        poses = None
        for (i, t), line in zip(
            islice(frames(drive, sensors), last + 1), islice(stream, last + 1), strict=True
        ):
            if i < first:
                continue
            row = json.loads(line)
            shape = (row["height"], row["width"])
            if poses is None:
                original_shape = shape
                poses = frame_cameras(drive, range(first, last + 1), shape)
            n, stamp, camera, source, lens = next(poses)
            if (
                n != i
                or row["frame"] != i
                or not abs(t - row["seconds"]) <= 1e-6
                or abs(t - stamp) > 1e-6
                or shape != original_shape
            ):
                raise ValueError(f"Misaligned predictions at frame {i}")
            if lens is not None:
                lens = np.asarray(lens) * np.tile([WIDTH / shape[1], HEIGHT / shape[0]], 2)
            pose = sensors.pose(t)
            step = None
            if pose is not None and previous is not None:
                t0, d0, yaw0 = previous
                ds, dy = pose[0] - d0, pose[1] - yaw0
                if 0 < t - t0 <= 0.1 and sensors.last_break < t0 and 0 <= ds < 6 and abs(dy) < 0.15:
                    step = ds, dy
            previous = (t, *pose) if pose is not None else None
            indices, status = pair(row["lines"])
            curves = [road_curve(l, camera, lens) for l in row["lines"]]
            record = dict(
                frame=i,
                seconds=t,
                speed_m_s=sensors.speed,
                step_m=step[0] if step else None,
                yaw_rad=step[1] if step else None,
                camera=source,
                paint=int(row["paint"] is not None),
                cond=int(indices is not None),
                reason=status,
            )
            views = {}
            for name, tracker in trackers.items():
                reason = tracker.update(i, t, curves, indices, step)
                record[name] = int(reason in VALID)
                record[name + "_status"] = reason
                record[name + "_width_m"] = tracker.width()
                views[name] = []
                for side, m in zip(("left", "right"), tracker.marks):
                    record[f"{name}_{side}_source"] = m.frame if m else None
                    record[f"{name}_{side}_age_s"] = t - m.time if m else None
                    xy = image_curve(m.points, camera, lens) if m else None
                    views[name].append(xy.round(3).tolist() if xy is not None else [])
            yield record, views
    if poses is None or i != last:
        raise ValueError("Incomplete replay window")


def summary(rows, end_time):
    t = np.array([r["seconds"] for r in rows] + [end_time])
    result = {}
    for method in ("paint", "cond", "static", "coast", "hold", "motion"):
        ok = np.array([r[method] for r in rows], bool)
        edges = np.diff(np.r_[0, ~ok, 0])
        gaps = [
            dict(first=rows[a]["frame"], last=rows[b - 1]["frame"], seconds=float(t[b] - t[a]))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        ]
        result[method] = dict(
            frames=int(ok.sum()),
            gaps=gaps,
            longest_s=max((g["seconds"] for g in gaps), default=0.0),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("drive")
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument(
        "--end",
        type=int,
        required=True,
        help="Last scored frame, inclusive. One timestamp must follow it.",
    )
    args = p.parse_args()
    if not 0 <= args.start <= args.end:
        p.error("Invalid interval")
    drive = resolve_drive(args.drive)
    results = list(replay(drive, args.predictions, max(0, args.start - 60), args.end))
    with (drive / "timestamps.csv").open(newline="") as stream:
        timestamps = list(csv.DictReader(stream))
    if args.end + 1 >= len(timestamps):
        p.error("The last scored frame must have a following timestamp")
    end_time = (int(timestamps[args.end + 1]["uptime_ns"]) - int(timestamps[0]["uptime_ns"])) / 1e9
    rows = [record for record, _ in results if record["frame"] >= args.start]
    data = summary(rows, end_time)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "frames.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "tracks.jsonl").open("x") as stream:
        for record, views in results:
            if record["frame"] >= args.start:
                print(
                    json.dumps(dict(frame=record["frame"], **views), allow_nan=False), file=stream
                )
    (args.output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    for name, stats in data.items():
        print(f"{name:>7}  {stats['frames']}/{len(rows)}  longest gap {stats['longest_s']:.3f} s")


if __name__ == "__main__":
    main()
