"""Causal vehicle localization in metric map coordinates from GPS, IMU and lane paint."""

from dataclasses import dataclass
import math

import numpy as np


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def axes(yaw):
    """Columns are forward and right. Positive yaw turns right in the CARLA plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Reading:
    time: float  # seconds
    x: float  # reported antenna position in metres
    y: float
    yaw: float  # vehicle heading in the map frame, radians
    speed: float  # m/s
    yaw_rate: float  # rad/s
    antenna_forward: float = 0.0  # relative to vehicle reference
    antenna_right: float = 0.0  # metres, in vehicle axes, independent of GPS noise


class Route:
    """One ordered plan. Match in the map frame before sampling in the car frame."""

    def __init__(self, xy, geojson=None):
        self.xy = np.asarray(xy, dtype=np.float64)
        if (
            self.xy.ndim != 2
            or self.xy.shape[1] != 2
            or len(self.xy) < 2
            or not np.isfinite(self.xy).all()
        ):
            raise ValueError("Expected a finite route polyline")
        diff = np.diff(self.xy, axis=0)
        self.length = np.linalg.norm(diff, axis=1)
        if self.length.min() < 1e-5:
            raise ValueError("Duplicate route vertices")
        self.tangent = diff / self.length[:, None]
        self.vertex_dist = np.r_[0.0, self.length.cumsum()]
        self.geojson = geojson or {}

    def nearest(self, points):
        delta = points[:, None, :] - self.xy[:-1]
        along = np.clip((delta * self.tangent).sum(2), 0, self.length)
        residual = delta - along[..., None] * self.tangent
        index = (residual**2).sum(2).argmin(1)
        rows = np.arange(len(index))
        return (
            self.vertex_dist[index] + along[rows, index],
            self.tangent[index],
            residual[rows, index],
        )

    def local(self, pose):
        progress = self.nearest(pose[None, :2])[0][0]
        forward, right = ((self.xy - pose[:2]) @ axes(pose[2])).T
        return progress, (self.vertex_dist - progress, right, forward)


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with CARLA forward/right/up mount, independent of world pose."""

    intrinsic: np.ndarray
    cam2ego: np.ndarray
    width: int
    height: int

    def project(self, xyz):
        local = (xyz - self.cam2ego[:3, 3]) @ self.cam2ego[:3, :3]
        f, r, z = local.T
        uvw = np.column_stack((r, -z, f)) @ self.intrinsic.T
        uv = uvw[:, :2] / np.maximum(f[:, None], 1.0)
        inside = (f > 1) & (uv >= 0).all(1) & (uv < [self.width, self.height]).all(1)
        return uv, inside

    def ground(self, uv):
        """Intersect individual image rays with local ground. No image warp."""
        screen = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(self.intrinsic).T
        rays = screen[:, [2, 0, 1]] * [1, 1, -1] @ self.cam2ego[:3, :3].T
        offset = self.cam2ego[:3, 3]
        scale = -offset[2] / np.where(rays[:, 2] < -1e-6, rays[:, 2], np.nan)
        return offset[:2] + scale[:, None] * rays[:, :2]


def lane_centers(probability, camera):
    """Extract paired paint observations (forward, right, confidence) from predicted labels."""
    _, h, w = probability.shape
    rows, cols = np.mgrid[int(0.55 * h) : h, :w]
    uv = (np.column_stack((cols.ravel(), rows.ravel())) + 0.5) * [
        camera.width / w,
        camera.height / h,
    ] - 0.5
    ground = camera.ground(uv).reshape(*rows.shape, 2)
    f, r = ground.transpose(2, 0, 1)
    paint = probability[2, rows, cols]
    road = probability[1, rows, cols]
    use = (f >= 5) & (f <= 24) & (np.abs(r) > 0.55) & (np.abs(r) < 3.1)
    peaks = []
    for sign in (-1, 1):
        # Avoid mixing a strong line with paint from an adjacent lane.
        score = np.where(use & (r * sign > 0), paint, 0)
        best = score.argmax(1)
        weights = np.where(abs(cols - best[:, None]) <= 2, score, 0)
        mean = (np.nan_to_num(ground) * weights[..., None]).sum(1) / np.maximum(
            weights.sum(1)[:, None], 1e-6
        )
        peaks.append((mean, score.max(1)))
    (left, lconf), (right, rconf) = peaks
    center = 0.5 * (left + right)
    width = np.linalg.norm(right - left, axis=1)
    confidence = np.sqrt(lconf * rconf)
    paired = (
        (width >= 2.55)
        & (width <= 4.4)
        & (np.minimum(lconf, rconf) >= 0.14)
        & (confidence >= 0.23)
        & (road[:, w // 2] > 0.4)
    )
    obs = np.column_stack((center, confidence))[paired]
    if len(obs) < 3 or np.ptp(obs[:, 0]) < 0.65:
        return np.empty((0, 3))
    return obs


def refine(route, prior, obs):
    """Three robust Gauss-Newton steps for x, y and yaw around a motion prior."""
    if len(obs) < 3 or not np.isfinite(obs).all():
        return prior.copy(), 0
    local = obs[:, :2]
    # Fit the observed lane direction. Reject scattered or implausible paint pairs.
    if np.ptp(local[:, 0]) < 0.65:
        return prior.copy(), 0
    k, b = np.polyfit(local[:, 0], local[:, 1], 1, w=obs[:, 2])
    inlier = np.abs(local[:, 1] - k * local[:, 0] - b) < 0.32
    if abs(k) > 0.45 or inlier.sum() < 3 or inlier.mean() < 0.65:
        return prior.copy(), 0
    pose = prior.copy()
    precision = np.diag(1 / np.square([0.30, 0.30, math.radians(0.45)]))
    for _ in range(3):
        rot = axes(pose[2])
        rotated = local @ rot.T
        s, direction, residual = route.nearest(rotated + pose[:2])
        normal = direction[:, ::-1] * [-1, 1]
        error = (normal * residual).sum(1)
        mismatch = wrap(np.arctan2(direction[:, 1], direction[:, 0]) - pose[2] - math.atan(k))
        # Straight paint is weak evidence when a plan bends away. Ignore endpoints,
        # opposing lanes and large deviations such as an active lane change.
        active = (
            inlier
            & (s > 0)
            & (s < route.vertex_dist[-1])
            & (abs(mismatch) < 0.35)
            & (abs(error) < 1.5)
        )
        if active.sum() < 3:
            return prior.copy(), 0
        confidence = active * obs[:, 2] * np.exp(-0.5 * (mismatch / 0.14) ** 2)
        if confidence.sum() < 0.4:
            return prior.copy(), 0
        robust = np.minimum(1.0, 0.40 / np.maximum(np.abs(error), 1e-8))
        w = confidence * robust / (len(obs) * 0.21**2)
        derivative = rotated[:, ::-1] * [-1, 1]
        jac = np.column_stack((normal, (derivative * normal).sum(1)))
        hessian = precision + (jac.T * w) @ jac
        gradient = precision @ (pose - prior) + jac.T @ (w * error)
        pose -= np.linalg.solve(hessian, gradient)
    pose[2] = wrap(pose[2])
    return pose, int(active.sum())


@dataclass(frozen=True)
class Estimate:
    navigation: np.ndarray
    corrected: np.ndarray
    support: int


class Tracker:
    """One instance per route and continuous sensor stream."""

    def __init__(self, route):
        self.route = route
        self.reset()

    def reset(self):
        self.previous = None
        self.last = None

    def step(self, reading, lanes):
        if not np.isfinite(list(vars(reading).values())).all():
            raise ValueError("Non-finite motion observation")
        dt = 0 if self.last is None else reading.time - self.last.time
        heading = wrap(reading.yaw)
        lever = [reading.antenna_forward, reading.antenna_right]
        gps = np.array([reading.x, reading.y]) - axes(heading) @ lever
        if self.previous is None or not 0 < dt <= 0.4:
            nav = np.r_[gps, heading]
            prior = nav.copy()
        else:
            prev = self.previous
            ds = 0.5 * (self.last.speed + reading.speed) * dt
            yaw_step = 0.5 * (self.last.yaw_rate + reading.yaw_rate) * dt
            predicted = prev.navigation[2] + yaw_step
            yaw = wrap(predicted + 0.88 * wrap(heading - predicted))
            motion = axes(prev.navigation[2] + 0.5 * wrap(yaw - prev.navigation[2]))[:, 0] * ds
            dead = prev.navigation[:2] + motion
            innovation = gps - dead
            gain = min(0.16, 0.45 / max(np.linalg.norm(innovation), 1e-8))
            nav = np.r_[dead + gain * innovation, yaw]
            # Transport the previous optimized pose with the same motion. Anchor it
            # to the independent GPS/IMU trajectory so missing evidence decays.
            delta = wrap(prev.corrected[2] - prev.navigation[2])
            prior = nav.copy()
            prior[:2] += 0.84 * (
                prev.corrected[:2] - prev.navigation[:2] + (axes(delta) @ motion - motion)
            )
            prior[2] = wrap(yaw + 0.45 * delta)
        corrected, support = refine(self.route, prior, lanes)
        change = corrected[:2] - nav[:2]
        corrected[:2] = nav[:2] + change * min(1.0, 1.25 / max(np.linalg.norm(change), 1e-8))
        corrected[2] = wrap(nav[2] + np.clip(wrap(corrected[2] - nav[2]), -0.025, 0.025))
        self.previous = Estimate(nav, corrected, support)
        self.last = reading
        return self.previous
