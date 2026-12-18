"""Reconstruct a driven path using future measurements. Offline replay only."""

import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

import numpy as np


def read_columns(path, names):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(names).issubset(rows.fieldnames or []):
            raise ValueError(f"{path} needs {', '.join(names)}")
        data = np.asarray([[float(row[key] or "nan") for key in names] for row in rows])
    if len(data) < 2:
        raise ValueError(f"Too few samples in {path}")
    return data.T


def integrate(t, values):
    return np.r_[0.0, np.cumsum(np.diff(t) * (values[1:] + values[:-1]) * 0.5)]


def validate_time(t, name, limit):
    dt = np.diff(t)
    if not np.isfinite(t).all() or np.any(dt <= 0) or dt.max() > limit:
        raise ValueError(f"Invalid or discontinuous {name} clock (max interval {dt.max():.3f}s)")


def read_positions(drive, timestamp, lat, lon):
    # Only accept the recorded trace for this capture, never a planned route.
    path = drive / "recorded_track.gpx"
    if path.exists():
        points = ET.parse(path).findall(".//{*}trkpt")
        if len(points) != len(timestamp):
            raise ValueError("Recorded GPX length differs from gps.csv")
        times = np.array(
            [
                datetime.fromisoformat(p.findtext("{*}time").replace("Z", "+00:00")).timestamp()
                * 1000
                for p in points
            ]
        )
        coords = np.array([[float(p.get("lat")), float(p.get("lon"))] for p in points])
        if (
            np.max(abs(times - timestamp)) > 1
            or np.max(abs(coords - np.column_stack((lat, lon)))) > 1e-6
        ):
            raise ValueError("Recorded GPX does not match this drive's GPS samples")
        lat, lon = coords.T
    # Local east/north plane, suitable for a neighborhood drive.
    east = (lon - lon[0]) * 111320 * np.cos(np.radians(lat[0]))
    north = (lat - lat[0]) * 111132
    return np.column_stack((east, north))


def speed_delay(ti, forward_accel, tg, speed):
    """Estimate GPS speed lag by comparing velocity changes over each fix interval."""
    # Accelerometer samples are noisy. Integrate over the actual GPS intervals
    # and compare changes, so stops and constant-speed sections need no heading.
    times = (tg[:-1] >= ti[0] + 1.25) & (tg[1:] <= ti[-1])
    dv = np.diff(speed)[times]
    if len(dv) < 12 or np.std(dv) < 0.25:
        return 0.0
    velocity = integrate(ti, forward_accel)
    delays = np.arange(0.0, 1.251, 0.05)
    scores = []
    for delay in delays:
        delta = np.diff(np.interp(tg - delay, ti, velocity))[times]
        scores.append(np.corrcoef(delta, dv)[0, 1] if np.std(delta) > 0.05 else 0.0)
    best = np.argmax(scores)
    if scores[best] < 0.6 or scores[best] - scores[0] < 0.025:
        return 0.0
    return float(delays[best])


def attitude(t, ti, gravity, distance):
    """Small relative pitch/roll adjustments. A road grade also tilts the car."""

    def filtered(angle):
        # Symmetric filter uses both sides of a frame without adding lag.
        grid = np.arange(t[0] - 0.4, t[-1] + 0.41, 0.01)
        kernel = np.hanning(71)
        values = np.convolve(np.interp(grid, ti, angle), kernel / kernel.sum(), mode="same")
        return np.degrees(np.interp(t, grid, values))

    pitch = filtered(np.arctan2(gravity[2], np.hypot(gravity[0], gravity[1])))
    roll = filtered(np.arctan2(gravity[1], np.abs(gravity[0])))
    # Compare to the road ahead in distance, so twenty seconds at a red
    # light carry no more weight than a brief stop in the same place.
    road_pitch = np.mean([np.interp(distance + d, distance, pitch) for d in range(1, 21)], axis=0)
    # Treat only part of the difference as tilt relative to the road. The
    # suspension, acceleration and cross slope also affect phone attitude.
    return (
        np.clip(0.45 * (pitch - road_pitch), -1.6, 1.6),
        np.clip(0.25 * (roll - np.median(roll)), -1.0, 1.0),
    )


def heading_bias(mid, offset, length, good):
    """Estimate slow gyro drift from GPS displacement alone, offline.

    Work relative to the circular mean so wrapping at north is harmless.
    Retain the single offset on short clips. On long drives, interpolate
    between well-supported estimates, including across stops.
    """
    weights = np.minimum(length[good], 12)
    mean = np.angle(np.sum(weights * np.exp(1j * offset[good])))
    error = np.angle(np.exp(1j * (offset[good] - mean)))
    times = mid[good]
    knots, corrections = [], []
    if times[-1] - times[0] > 120:
        # Reject reversing and large position jumps. A minute on either
        # side smooths fix noise while retaining slow changes in bias.
        usable = np.abs(error) < np.radians(30)
        for centre in np.arange(times[0], times[-1] + 15, 15):
            lo, hi = np.searchsorted(times, [centre - 60, centre + 60])
            w = weights[lo:hi] * usable[lo:hi] * (1 - abs(times[lo:hi] - centre) / 60)
            if w.sum() >= 40:
                knots.append(centre)
                corrections.append(np.average(error[lo:hi], weights=w))
    if len(knots) < 2:
        return np.full_like(mid, mean)
    return mean + np.interp(mid, knots, corrections)


def fuse(t, yaw, tg, gps, speed, accuracy, delay=0.0):
    """Use displacement to orient relative gyro angles, even across a stop."""
    step = np.diff(gps, axis=0)
    length = np.linalg.norm(step, axis=1)
    mid = (tg[:-1] + tg[1:]) / 2
    bearing = np.arctan2(step[:, 0], step[:, 1])
    offset = bearing - np.interp(mid, t, yaw)
    good = (length > 2) & (np.abs(np.diff(tg)) < 2) & (accuracy[1:] < 15)
    if not np.any(good):
        raise ValueError("Insufficient GPS displacement to establish travel direction")
    bias = heading_bias(mid, offset, length, good)
    heading = yaw + np.interp(t, mid, bias)

    # Reversing and motion below walking pace cannot be resolved reliably from
    # one GPS fix. Ignore drift at rest, and keep backward motion out of previews.
    # A single noisy fix at a traffic light must not hide the upcoming turn.
    reverse_step = (length > 0.6) & (np.cos(offset - bias) < -0.45)
    backwards = reverse_step & (np.r_[False, reverse_step[:-1]] | np.r_[reverse_step[1:], False])
    valid = np.interp(t, mid, backwards.astype(float)) < 0.5
    v = np.interp(t + delay, tg, speed)
    v[(v < 0.6) | ~valid] = 0
    distance = integrate(t, v)
    xy = np.column_stack([integrate(t, v * axis(heading)) for axis in (np.sin, np.cos)])

    # Correct accumulated position error slowly over travelled distance. Weight
    # duplicate fixes at a stop together so GPS wander cannot move a parked car.
    s = np.interp(tg, t, distance)
    residual = gps - np.column_stack([np.interp(tg, t, a) for a in xy.T])
    weights = np.clip(np.gradient(s), 0.03, 12) / np.maximum(accuracy, 2) ** 2
    if distance[-1] < 3:
        raise ValueError("Insufficient forward travel to project a path")
    anchors = np.arange(0, distance[-1] + 2, 2.0)
    correction = []
    for d in anchors:
        lo, hi = np.searchsorted(s, [d - 60, d + 60])
        w = weights[lo:hi] * np.exp(-0.5 * ((s[lo:hi] - d) / 16) ** 2)
        correction.append(np.average(residual[lo:hi], weights=w, axis=0))
    # A smooth cubic correction avoids direction changes at each GPS anchor.
    offset = np.asarray(correction)
    slope = np.gradient(offset, axis=0)
    u = distance / 2.0
    i = np.minimum(u.astype(int), len(anchors) - 2)
    v = (u - i)[:, None]
    xy += (1 - v) ** 2 * ((1 + 2 * v) * offset[i] + v * slope[i]) + v**2 * (
        (3 - 2 * v) * offset[i + 1] - (1 - v) * slope[i + 1]
    )
    return heading, xy, distance, valid


@dataclass
class Trajectory:
    time: np.ndarray
    heading: np.ndarray
    xy: np.ndarray
    distance: np.ndarray
    valid: np.ndarray
    pitch_up_deg: float
    tilt: tuple[np.ndarray, np.ndarray] | None = None
    speed_delay_s: float = 0.0

    @classmethod
    def load(cls, drive):
        frames, uptime, unix = read_columns(
            drive / "timestamps.csv", ["frame", "uptime_ns", "phone_unix_ns"]
        )
        if not np.array_equal(frames, np.arange(len(frames))):
            raise ValueError("Frame indices must be consecutive and zero-based")
        t = (uptime - uptime[0]) / 1e9
        fields = [
            f"{kind}_{axis}_{unit}"
            for kind, unit in (("gravity", "m_s2"), ("gyro", "rad_s"))
            for axis in "xyz"
        ]
        with (drive / "imu.csv").open(newline="") as stream:
            if "accel_z_m_s2" in next(csv.reader(stream), []):
                fields.append("accel_z_m_s2")
        imu = read_columns(drive / "imu.csv", ["uptime_ns", *fields])
        ti = (imu[0] - uptime[0]) / 1e9
        stamp, lat, lon, speed, accuracy = read_columns(
            drive / "gps.csv",
            ["timestamp_ms", "latitude", "longitude", "speed_m_s", "horizontal_accuracy_m"],
        )
        tg = (stamp - unix[0] / 1e6) / 1000
        for samples, name, gap in [(t, "frame", 0.5), (tg, "GPS", 4), (ti, "IMU", 0.25)]:
            validate_time(samples, name, gap)
        if ti[0] > 0.25 or ti[-1] < t[-1] - 0.25 or tg[0] > 2 or tg[-1] < t[-1] - 2:
            raise ValueError("Sensor times do not cover this video")
        if not all(np.isfinite(a).all() for a in (imu[:7], lat, lon, speed, accuracy)):
            raise ValueError("Replay requires complete GPS, speed, accuracy and IMU samples")
        xy = read_positions(drive, stamp, lat, lon)
        # Down-axis projection is independent of how the phone is mounted.
        gravity = imu[1:4]
        rate = (gravity * imu[4:7]).sum(axis=0) / np.maximum(np.linalg.norm(gravity, axis=0), 1.0)
        yaw = np.interp(t, ti, integrate(ti, rate))
        # For a forward-facing rear camera, the recorded Core Motion Z
        # signal tracks increases in GPS speed. Require agreement before shifting.
        delay = 0.0
        if len(imu) > 7 and np.isfinite(imu[7]).all():
            delay = speed_delay(ti, imu[7], tg, speed)
        path = fuse(t, yaw, tg, xy, speed, accuracy, delay)
        pitch = np.degrees(np.arcsin(np.clip(np.median(gravity[2]) / 9.80665, -1.0, 1.0)))
        return cls(t, *path, float(pitch), attitude(t, ti, gravity, path[2]), delay)

    def ahead(self, index, lookahead=45.0):
        """Sample the future trajectory by distance, in camera-right/forward metres."""
        if not self.valid[index]:
            return None
        origin = self.distance[index]
        last = np.searchsorted(self.distance, origin + lookahead, side="right")
        stop = np.flatnonzero(~self.valid[index:last])
        if len(stop):
            last = index + stop[0]
        end = self.distance[last - 1] - origin
        if end < 3:
            return None
        # Limit interpolation to this segment, including stationary intervals.
        s = self.distance[index:last] - origin
        query = np.arange(0, end, 0.25)
        offsets = self.xy[index:last] - self.xy[index]
        east, north = [np.interp(query, s, a) for a in offsets.T]
        h = self.heading[index]
        right = east * np.cos(h) - north * np.sin(h)
        forward = north * np.cos(h) + east * np.sin(h)
        return query, right, forward
