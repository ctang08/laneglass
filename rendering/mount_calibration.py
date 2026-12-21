"""Pavement tracking and camera mount fitting shared by live and offline calibration."""

from dataclasses import dataclass, replace

import cv2
import numpy as np


def correct(x, cov, residual, jacobian, noise):
    """Kalman measurement update. Joseph form keeps covariance positive."""
    gain = np.linalg.solve(jacobian @ cov @ jacobian.T + noise, jacobian @ cov).T
    left = np.eye(len(x)) - gain @ jacobian
    return x + gain @ residual, left @ cov @ left.T + gain @ noise @ gain.T


def tracks(first, second, masks):
    """Track road and surrounding scene separately so foliage can't crowd out paint."""
    a, b = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (first, second)]
    h, w = a.shape
    road, lane, car = masks
    pavement = (road > 100) | (lane > 64)
    use = cv2.dilate(car, np.ones((3, 3), np.uint8)) < 30
    points, on_road = [], []
    for surface in [True, False]:
        mask = cv2.resize(
            (use & (pavement == surface)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        mask[int(h * 0.91) :] = 0
        corners = cv2.goodFeaturesToTrack(a, 300, 0.003, 10, mask=mask, blockSize=5)
        if corners is not None:
            points.extend(corners[:, 0])
            on_road.extend([surface] * len(corners))
    if not points:
        return None
    p = np.array(points, np.float32)
    options = dict(winSize=(21, 21), maxLevel=4)
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
    good = (ok & rev).ravel().astype(bool) & (err.ravel() < 28)
    good &= (np.linalg.norm(back - p, axis=1) < 1.5) & (q > 0).all(1) & (q < [w, h]).all(1)
    return p[good], q[good], np.array(on_road)[good]


def rays(points, k):
    return np.column_stack(((points - k[2:]) / k[:2], np.ones(len(points))))


def direction(pitch, roll, yaw):
    """Unit road-forward and road-down axes expressed in Camera.project coordinates."""
    sp, sr, sy = np.sin([pitch, roll, yaw])
    cp, cr, cy = np.cos([pitch, roll, yaw])
    forward = np.array([cr * sy - sr * sp * cy, sr * sy + cr * sp * cy, cp * cy])
    down = np.array([-sr * cp, cr * cp, -sp])
    return forward, down


def angles(focus, roll):
    x, y = focus
    s, c = np.sin(roll), np.cos(roll)
    pitch = np.arctan(c * y - s * x)
    yaw = np.arctan((c * x + s * y) * np.cos(pitch))
    return pitch, yaw


@dataclass
class Observation:
    focus: np.ndarray
    height: float
    start: np.ndarray
    end: np.ndarray
    travel: float
    focal: np.ndarray

    def error_px(self, pose):
        p, r, y = np.radians([pose.pitch_up_deg, pose.roll_deg, pose.yaw_left_deg])
        forward, down = direction(p, r, y)
        q = self.start - (self.travel / pose.height_m * (self.start @ down))[:, None] * forward
        pred = q[:, :2] / np.maximum(q[:, 2:], 0.1)
        return float(np.median(np.linalg.norm((pred - self.end) * self.focal, axis=1)))


def observe(matches, k0, k1, rotation, travel, tilt):
    """Remove gyro rotation, intersect flow lines and infer scale on the road plane."""
    if matches is None:
        return None
    a, b, road = matches
    start = rays(a, k0)
    end = rays(b, k1) @ cv2.Rodrigues(rotation)[0].T
    end = end[:, :2] / end[:, 2:]
    flow = end - start[:, :2]
    size = np.linalg.norm(flow, axis=1)
    valid = size > 0.008
    if valid.sum() < 12:
        return None
    # Minimize perpendicular distance to the focus of expansion with a robust
    # loss. Faraway points with tiny motion give very noisy direction estimates.
    normal = np.column_stack((-flow[:, 1], flow[:, 0]))[valid] / size[valid, None]
    offset = (normal * start[valid, :2]).sum(axis=1)
    weights = np.minimum(size[valid] / 0.035, 1)
    w = weights
    for limit in [0.05, 0.025, 0.015, 0.012]:
        focus, _, _, sv = np.linalg.lstsq(normal * w[:, None], offset * w, rcond=None)
        if sv[1] < 0.12 * sv[0] or sv[0] < 1:
            return None
        deviation = np.abs(normal @ focus - offset)
        w = weights / np.sqrt(1 + (deviation / limit) ** 2)
    pitch, yaw = angles(focus, tilt[1])
    if (deviation < 0.03).sum() < 10 or abs(pitch - tilt[0]) > 0.12 or abs(yaw) > 0.45:
        return None
    forward, down = direction(pitch, tilt[1], yaw)
    # For derotated normalized rays, end - start = alpha * (start - focus).
    # Solving end ~ start - travel / height * (start . down) * forward
    # yields a metric height observation for each pavement track.
    radial = start[:, :2] - focus
    radius = np.linalg.norm(radial, axis=1)
    alpha = (flow * radial).sum(axis=1) / np.maximum(radius**2, 1e-9)
    scale = start @ down
    cross = np.linalg.norm(flow - alpha[:, None] * radial, axis=1)
    keep = road & valid & (scale > 0.075) & (scale < 0.36) & (alpha > 0.035) & (cross < 0.004)
    if keep.sum() < 5:
        return None
    heights = travel * forward[2] * scale[keep] * (1 + 1 / alpha[keep])
    height = np.median(heights)
    if not 0.65 < height < 2.35 or np.median(abs(heights - height)) > 0.15 * height:
        return None
    return Observation(focus, float(height), start[keep], end[keep], travel, k1[:2])


def focus_model(state, roll):
    """Project the direction of travel and return its Jacobian for the mount EKF."""
    pitch, yaw, height = state
    cp, cy = np.cos([pitch, yaw])
    tx, ty = np.tan(yaw) / cp, np.tan(pitch)
    c, s = np.cos(roll), np.sin(roll)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    jac = np.array([[tx * ty, 1 / (cy * cy * cp), 0], [1 / cp**2, 0, 0], [0, 0, 1]])
    return rot @ [tx, ty, height], rot @ jac


def fit_mount(camera, time, gravity, samples):
    """Fit a batch of pair observations using only the supplied timestamps and tilt."""
    if len(samples) < 5:
        return camera, []
    raw = np.array([[*angles(s.focus, gravity[i, 1]), s.height] for i, s in samples.items()])
    # A few frames of glare or passing vehicles should not initialize the filter.
    center = np.median(raw, axis=0)
    consistent = np.all(abs(raw - center) < [np.radians(3), np.radians(3), 0.55], axis=1)
    x = np.array(
        [np.median(gravity[:, 0]), np.radians(camera.yaw_left_deg), camera.height_m]
    )
    cov = np.diag(np.square([np.radians(6), np.radians(15), 0.5]))
    accepted = []
    for (i, obs), good in zip(samples.items(), consistent):
        if not good:
            continue
        pred, jac = focus_model(x, gravity[i, 1])
        residual = np.r_[obs.focus, obs.height] - pred
        # One update per pair. Tracks share GPS, gyro and road-plane errors.
        noise = np.diag(np.square([0.026, 0.026, 0.28])) * max(1, 12 / len(obs.start))
        if residual @ np.linalg.solve(jac @ cov @ jac.T + noise, residual) > 14:
            continue
        x, cov = correct(x, cov, residual, jac, noise)
        accepted.append(i)
    if (
        len(accepted) < max(5, len(raw) * 0.5)
        or time[accepted[-1]] - time[accepted[0]] < 3
    ):
        return camera, []
    return (
        replace(
            camera,
            pitch_up_deg=float(np.degrees(x[0])),
            yaw_left_deg=float(np.degrees(x[1])),
            roll_deg=float(np.degrees(np.median(gravity[:, 1]))),
            height_m=float(x[2]),
        ),
        accepted,
    )
