"""Offline calibration for a rigid, forward-facing landscape phone on a car."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from trajectory import integrate, read_columns, speed_delay, validate_time


def correct(x, cov, residual, jacobian, noise):
    """Kalman measurement update. Joseph form keeps covariance positive."""
    gain = np.linalg.solve(jacobian @ cov @ jacobian.T + noise, jacobian @ cov).T
    left = np.eye(len(x)) - gain @ jacobian
    return x + gain @ residual, left @ cov @ left.T + gain @ noise @ gain.T


def filter_speed(t, ti, acceleration, tg, gps_speed, sigma):
    """Predict speed and accelerometer bias, applying each GPS fix exactly once."""
    times = np.union1d(t, tg)
    dv = np.diff(np.interp(times, ti, integrate(ti, acceleration)), prepend=0.0)
    dt = np.diff(times, prepend=times[0])
    x = np.zeros(2)
    cov = np.diag([9.0, 0.5**2])
    result = np.empty((len(times), 3))
    last_fix = -np.inf
    k = 0
    for i, now in enumerate(times):
        if i and np.isfinite(last_fix):
            x[0] += dv[i] - x[1] * dt[i]
            transition = np.array([[1, -dt[i]], [0, 1]])
            cov = transition @ cov @ transition.T + np.diag([0.55**2, 0.08**2]) * dt[i]
        if k < len(tg) and tg[k] == now:
            variance = max(0.25, sigma[k]) ** 2
            delta = gps_speed[k] - x[0]
            if now - last_fix > 3:
                # Do not extrapolate velocity across a GPS outage.
                x = np.array([gps_speed[k], 0.0])
                cov = np.diag([variance, 0.5**2])
                last_fix = now
            elif abs(delta) < 4 * np.sqrt(cov[0, 0] + variance):
                x, cov = correct(x, cov, [delta], np.array([[1.0, 0.0]]), np.array([[variance]]))
                last_fix = now
            k += 1
        x[0] = max(x[0], 0)
        result[i] = x[0], np.sqrt(cov[0, 0]), now - last_fix
    return result[np.searchsorted(times, t)].T


@dataclass
class Motion:
    time: np.ndarray
    speed: np.ndarray
    distance: np.ndarray
    reliable: np.ndarray
    gravity: np.ndarray
    rotation: np.ndarray
    tilt: np.ndarray
    delay: float

    @classmethod
    def load(cls, drive):
        frames, uptime, unix = read_columns(
            drive / "timestamps.csv", ["frame", "uptime_ns", "phone_unix_ns"]
        )
        if not np.array_equal(frames, np.arange(len(frames))):
            raise ValueError("Expected consecutive zero-based frames")
        t = (uptime - uptime[0]) / 1e9
        fields = [
            f"{sensor}_{axis}_{unit}"
            for sensor, unit in (("gravity", "m_s2"), ("gyro", "rad_s"))
            for axis in "xyz"
        ]
        imu = read_columns(drive / "imu.csv", ["uptime_ns", *fields, "accel_z_m_s2"])
        ti = (imu[0] - uptime[0]) / 1e9
        stamp, speed, sigma = read_columns(
            drive / "gps.csv", ["timestamp_ms", "speed_m_s", "speed_accuracy_m_s"]
        )
        tg = (stamp - unix[0] / 1e6) / 1000
        for times, name, limit in [(t, "frame", 0.5), (ti, "IMU", 0.25), (tg, "GPS", np.inf)]:
            validate_time(times, name, limit)
        if ti[0] > 0.15 or ti[-1] < t[-1] - 0.15 or not np.isfinite(imu).all():
            raise ValueError("IMU must cover the video with finite readings")
        valid = np.isfinite(speed) & (speed >= 0) & np.isfinite(sigma) & (sigma >= 0) & (sigma <= 3)
        tg, speed, sigma = tg[valid], speed[valid], sigma[valid]
        if len(tg) < 2 or tg[-1] < 0 or tg[0] > t[-1]:
            raise ValueError("Too few usable GPS speeds during recording")
        delay = speed_delay(ti, imu[7], tg, speed)
        tg -= delay
        # Core Motion Z increases with forward speed in these rear-camera logs.
        v, std, age = filter_speed(t, ti, imu[7], tg, speed, sigma)
        reliable = (age <= 1.1) & (std < np.minimum(1.5, 0.18 * v)) & (v >= 4)

        # Device axes to camera right/down/forward. For gravity along -X,
        # these are -Y, -X, -Z. Invert the first two in opposite landscape.
        side = np.sign(np.median(imu[1]))
        norm = np.linalg.norm(imu[1:4], axis=0)
        if np.any((norm < 8) | (norm > 11) | (side * imu[1] < 7)):
            raise ValueError("Expected a fixed landscape phone and valid gravity")
        gravity = np.stack([side * imu[2], side * imu[1], -imu[3]], axis=1) / norm[:, None]
        gyro = np.stack([side * imu[5], side * imu[4], -imu[6]], axis=1)
        pitch = np.arcsin(-gravity[:, 2])
        roll = np.arctan2(-gravity[:, 0], gravity[:, 1])
        # d(gravity)/dt = gravity cross angular velocity in camera coordinates.
        dg = np.cross(gravity, gyro)
        pitch_rate = -dg[:, 2] / np.cos(pitch)
        roll_rate = (dg[:, 1] * gravity[:, 0] - dg[:, 0] * gravity[:, 1]) / np.cos(pitch) ** 2

        def sample(*values):
            return np.column_stack([np.interp(t, ti, a) for a in values])

        return cls(
            t,
            v,
            integrate(t, v),
            reliable,
            sample(pitch, roll),
            sample(*(integrate(ti, a) for a in gyro.T)),
            sample(integrate(ti, pitch_rate), integrate(ti, roll_rate)),
            delay,
        )

    def pairs(self, step):
        """Short straight, non-overlapping intervals with a usable baseline."""
        for i in range(0, len(self.time) - 1, step):
            if not self.reliable[i]:
                continue
            # Pick the closest available frame to 1.25 m of forward travel.
            segment = self.distance[i + 1 : i + step] - self.distance[i]
            j = i + 1 + int(np.argmin(abs(segment - 1.25)))
            travel = self.distance[j] - self.distance[i]
            if not self.reliable[i : j + 1].all() or not 0.65 < travel < 2.0:
                continue
            angle = self.rotation[j] - self.rotation[i]
            dt = self.time[j] - self.time[i]
            if (
                dt > 0.35
                or abs(angle[1]) > np.radians(3.5) * dt
                or np.linalg.norm(angle) > np.radians(1)
            ):
                continue
            yield i, j, travel, angle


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


def estimate_mount(camera, motion, samples):
    """Estimate a constant pitch reference, yaw and height from straight runs."""
    return fit_mount(camera, motion.time, motion.gravity, samples)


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


def filter_tilt(motion, mount, fitted):
    """Gyro prediction + gravity correction, then subtract slow road grade/bank."""
    tilt = np.empty_like(motion.gravity)
    tilt[0] = motion.gravity[0]
    # Independent scalar Kalman filters with identical noise on the two axes.
    variance = np.radians(0.25) ** 2
    for i, dt in enumerate(np.diff(motion.time), 1):
        pred = tilt[i - 1] + motion.tilt[i] - motion.tilt[i - 1]
        variance += dt * np.radians(0.20) ** 2
        gain = variance / (variance + np.radians(0.45) ** 2)
        tilt[i] = pred + gain * (motion.gravity[i] - pred)
        variance *= 1 - gain
    if fitted:
        # A steady hill tilts phone and pavement together. Use a spatial window
        # so a long stop doesn't dominate. Retain faster suspension motion.
        distance = motion.distance
        offsets = np.arange(-12, 13, 2)
        for col, ref in zip(tilt.T, [mount.pitch_up_deg, mount.roll_deg]):
            road = np.mean([np.interp(distance + d, distance, col) for d in offsets], axis=0)
            col += np.radians(ref) - road
    return np.degrees(tilt)
