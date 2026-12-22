"""Optional near-field alignment of a planned road to the occupied lane."""

from dataclasses import dataclass

import cv2
import numpy as np

from nn.shared.road_graph import DISTANCES, sample


# Forward positions in metres. Ignore distant intersections and the hood.
PROBES = np.arange(6.0, 13.1, 0.5)
ORIGIN = 7.0


@dataclass(frozen=True)
class Lane:
    right: float  # centre at ORIGIN, metres right of the vehicle
    slope: float  # lateral metres per forward metre
    source: str

    def at(self, forward):
        return self.right + self.slope * (forward - ORIGIN)


def curve_samples(camera, uv):
    """Convert a detected image polyline to lateral samples without extrapolation."""
    uv = np.asarray(uv, dtype=float)
    if not uv.size:
        return None
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("Expected a curve of (column, row) points")
    good = ((uv >= 0) & (uv < [camera.width, camera.height])).all(1)
    xy = camera.ground(uv[good])
    xy = xy[np.isfinite(xy).all(1) & (xy[:, 0] > 0)]
    if len(xy) < 4:
        return None
    if xy[-1, 0] < xy[0, 0]:
        xy = xy[::-1]
    if np.any(np.diff(xy[:, 0]) <= 0):
        return None
    return np.interp(PROBES, *xy.T, left=np.nan, right=np.nan)


def stripe_samples(camera, paint):
    """Search a registered lane-probability map on both sides of the car."""
    if paint.ndim != 2 or not paint.size:
        raise ValueError("Expected a 2D lane probability map")
    h, w = paint.shape
    lateral = np.arange(-4.0, 4.01, 0.05)
    f, r = np.meshgrid(PROBES, lateral, indexing="ij")
    xyz = np.column_stack([f.ravel(), r.ravel(), np.zeros(f.size)])
    uv, inside = camera.project(xyz)
    scale = np.array([w / camera.width, h / camera.height])
    grid = ((uv + 0.5) * scale - 0.5).reshape(*r.shape, 2).astype("f4")
    score = cv2.remap(paint.astype("f4"), grid, None, cv2.INTER_LINEAR)
    for side in (-1, 1):
        use = inside.reshape(r.shape) & (side * r > 0.5) & (score >= 0.45)
        peak = np.where(use, score, 0).argmax(1)
        weights = np.where(use & (abs(r - lateral[peak, None]) < 0.3), score, 0)
        den = weights.sum(1)
        yield np.where(den > 0, (weights * r).sum(1) / np.maximum(den, 1e-6), np.nan)


def boundary(samples):
    """Fit a local tangent and reject short, scattered or transverse detections."""
    if samples is None:
        return None
    keep = np.isfinite(samples)
    for _ in range(2):
        if keep.sum() < 6 or PROBES[keep][0] > 8.5 or np.ptp(PROBES[keep]) < 3:
            return None
        k, x = np.polyfit(PROBES[keep] - ORIGIN, samples[keep], 1)
        keep &= abs(samples - x - k * (PROBES - ORIGIN)) < 0.22
    if keep.sum() < 6 or abs(k) > 0.35 or not 0.55 < abs(x) < 4:
        return None
    return Lane(float(x), float(k), "boundary")


def observe(camera, curves=(), paint=None, width_m=3.6):
    """Estimate the nearest bracketing lane in vehicle coordinates.

    Curves and paint must use the camera's image coordinates. A single
    boundary carries uncertainty about lane width, parking and shoulders.
    """
    if not 2.5 <= width_m <= 4.5:
        raise ValueError("Expected a lane width in metres")
    lines = [boundary(curve_samples(camera, uv)) for uv in curves]
    if paint is not None:
        lines.extend(boundary(row) for row in stripe_samples(camera, paint))
    left, right = [
        min(
            (b for b in lines if b and b.right * side > 0), key=lambda b: abs(b.right), default=None
        )
        for side in (-1, 1)
    ]
    if left and right:
        span = right.at(PROBES) - left.at(PROBES)
        if (span < 2.5).any():
            return None
        if (span <= 4.5).all() and abs(right.slope - left.slope) < 0.14:
            return Lane((right.right + left.right) / 2, (right.slope + left.slope) / 2, "pair")
        # Do not average the two curbs of a wide, possibly two-way road.
        if abs(abs(left.right) - right.right) < 0.45:
            return None
    edge = min((b for b in (left, right) if b), key=lambda b: abs(b.right), default=None)
    if edge is None or abs(edge.right) > 3.1:
        return None
    # Give the half-width estimate and the vehicle centre equal weight.
    center = edge.right - np.copysign(width_m / 2, edge.right)
    return Lane(float(0.5 * center), edge.slope, "left" if edge.right < 0 else "right")


@dataclass(frozen=True)
class Alignment:
    shift_m: float = 0.0
    source: str = "map"
    end_m: float = 40.0

    def apply(self, path):
        """Translate the nearby route and taper to zero before a decision."""
        if not self.shift_m:
            return path
        s, r, f = path
        # Include the query stations even on sparse map segments.
        x = np.union1d(s, DISTANCES[(DISTANCES >= s[0]) & (DISTANCES <= s[-1])])
        u = np.clip((self.end_m - x) / (self.end_m - 10), 0, 1)
        weight = u**2 * (3 - 2 * u)
        return x, np.interp(x, s, r) + self.shift_m * weight, np.interp(x, s, f)


class LaneAligner:
    """One causal, short-lived lane estimate per route. Do not update the GPS pose."""

    def __init__(self):
        self.route = self.time = self.last_seen = self.lane = None
        self.confirmed = False

    def step(self, route, pose, time, lane):
        if not np.isfinite(time):
            raise ValueError("Nonfinite timestamp")
        if lane is not None and not np.isfinite([lane.right, lane.slope]).all():
            lane = None
        if route is not self.route or not 0 < time - self.time <= 0.3:
            self.lane = None
            self.confirmed = False
        self.route, self.time = route, time
        if self.lane and time - self.last_seen >= 0.5:
            self.lane = None
            self.confirmed = False
        if lane is not None:
            if (
                self.lane
                and abs(lane.right - self.lane.right) < 0.85
                and abs(lane.slope - self.lane.slope) < 0.22
            ):
                self.lane = Lane(
                    (lane.right + self.lane.right) / 2,
                    (lane.slope + self.lane.slope) / 2,
                    lane.source,
                )
                self.confirmed = True
            else:
                self.lane = lane
                self.confirmed = False
            self.last_seen = time
        if not self.confirmed:
            return Alignment()

        progress, path = route.local(pose)
        end = 40.0
        for j in route.geojson.get("properties", {}).get("junctions", []):
            ahead = route.vertex_dist[j["vertex"]] - progress
            if ahead > 0:
                end = min(end, ahead)
        if end <= 15 or path[0][-1] < 10:
            return Alignment()
        right, forward = sample(path)[:2].T
        if forward[0] < 3 or np.diff(forward)[0] < 3:
            return Alignment()
        delta = self.lane.at(forward) - right
        # A different heading or a discrepancy beyond one lane is ambiguous.
        if abs(delta[1] - delta[0]) > 1.8 or abs(delta.mean()) > 4:
            return Alignment()
        weight = np.clip((0.5 - (time - self.last_seen)) / 0.3, 0, 1)
        shift = float(np.clip(delta.mean(), -3.6, 3.6) * weight)
        return Alignment(shift, self.lane.source if lane else "held", end)
