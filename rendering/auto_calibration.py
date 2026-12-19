"""Causal mount estimation for the USB preview, independent of route and lane choice."""

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from nn.ipm_calibration import angles, fit_mount, observe, tracks
from replay_navigation import lens_parameters

TARGET_SECONDS = 20.0
PROBE_PERIOD = 0.4


@dataclass(frozen=True)
class Reading:
    time: float
    speed: float
    tilt: tuple  # pitch and roll in radians
    rotation: tuple  # integrated camera-frame gyro, radians
    generation: int
    pause: str = ""
    motion_valid: bool = True


class Sensors:
    """Accumulate each arrived, exposure-eligible measurement once, even without a route."""

    def __init__(self):
        self.fix_time = self.imu_time = self.unsteady = -math.inf
        self.speed = self.accuracy = self.sigma = math.nan
        self.side = 0
        self.turn = self.acceleration = 0.0
        self.rotation = np.zeros(3)
        self.tilt = (0.0, 0.0)
        self.generation = 0

    def fix(self, t, speed, accuracy, sigma):
        self.fix_time = t
        self.speed = speed if speed is not None else math.nan
        self.accuracy = accuracy
        self.sigma = sigma if sigma is not None else math.nan

    def motion(self, t, gyro, gravity, acceleration):
        dt = t - self.imu_time
        self.imu_time = t
        x, y, z = gravity
        side = 1 if x > 0 else -1
        if not (8 < math.hypot(x, y, z) < 11 and abs(x) > 7):
            if self.side:
                self.generation += 1
            self.side = 0
            return
        if side != self.side or not 0 < dt <= 0.25 or math.hypot(*gyro) > math.radians(75):
            self.generation += 1
            self.rotation.fill(0)
            self.turn = self.acceleration = 0.0
            self.unsteady = t
        else:
            self.rotation += np.array([side * gyro[1], side * gyro[0], -gyro[2]]) * dt
            # Ignore short mount vibrations here. Still integrate the full gyro for flow.
            gain = 1 - math.exp(-dt / 0.12)
            self.turn += gain * (gyro[0] - self.turn)
            self.acceleration += gain * (acceleration - self.acceleration)
            if t >= self.fix_time:
                self.speed += acceleration * dt
        self.side = side
        self.tilt = (math.atan2(z, math.hypot(x, y)), math.atan2(-side * y, abs(x)))
        if abs(self.acceleration) > 2.5 or abs(self.turn) > math.radians(5) or dt > 0.06:
            self.unsteady = t

    def sample(self, t):
        pause = ""
        if not self.side:
            pause = "Mount upright in landscape"
        elif not 0 <= t - self.imu_time <= 0.10:
            pause = "Waiting for motion"
        elif not (0 <= t - self.fix_time <= 1.5 and 0 < self.accuracy <= 15):
            pause = "Waiting for GPS"
        elif not math.isfinite(self.speed) or self.speed < 4:
            pause = "Waiting for travel"
        elif not 0 <= self.sigma <= min(1.5, 0.18 * self.speed):
            pause = "Uncertain speed"
        elif t - self.unsteady < 0.18:
            pause = "Waiting for steady travel"
        return Reading(
            t,
            self.speed,
            self.tilt,
            tuple(self.rotation),
            self.generation,
            pause,
            bool(self.side and 0 <= t - self.imu_time <= 0.10),
        )


class RoadObserver:
    """Only the worker touches this detector. Never run inference on the USB thread."""

    def __init__(self):
        self.detector = None

    def __call__(self, first, second, k0, k1, spin, travel, tilt):
        from nn.ribbon_vision import extract
        from yolop import create_session

        if self.detector is None:
            self.detector = create_session(threads=3)
        masks = extract(self.detector, first)[0][1:]
        matches = tracks(first, second, masks)
        return observe(matches, k0, k1, spin, travel, tilt)


class AutoCalibration:
    """One visual probe per short block of steady travel. Keep at most one job in flight."""

    def __init__(self, camera, executor, observer=None):
        self.base = camera
        self.executor = executor
        self.observer = observer or RoadObserver()
        self.pending = None
        self.identity = None
        self.last = None
        self.reset()

    def reset(self):
        if self.pending is not None:
            self.pending.cancel()
        self.pending = self.anchor = self.block = None
        self.next_probe = -math.inf
        self.samples = deque(maxlen=64)
        self.seconds = 0.0
        self.mount = self.error = None
        self.disagreements = 0
        self.reason = "Waiting for steady travel"

    def _fit(self):
        times, tilt, obs = zip(*self.samples)
        # Never fit on the check pairs. Limit history so poor early evidence can age out.
        fit = {i: o for i, o in enumerate(obs) if i % 5 != 4}
        candidate, used = fit_mount(self.base, np.asarray(times), np.asarray(tilt), fit)
        self.error = None
        if len(used) < max(20, 0.7 * len(fit)):
            return
        pp = np.array([angles(obs[i].focus, tilt[i][1]) for i in used])
        rolls = np.degrees([tilt[i][1] for i in used])
        values = np.column_stack((np.degrees(pp), rolls, [obs[i].height for i in used]))
        spread = np.median(abs(values - np.median(values, axis=0)), axis=0)
        if np.any(spread > [1.5, 1.5, 1.5, 0.20]):
            return
        # A gross mismatch should not turn into a confident projection at the deadline.
        errors = [o.error_px(candidate) for o in obs[4::5]]
        self.error = float(np.median(errors))
        if self.error <= 4.0 and np.mean(np.asarray(errors) <= 6.0) >= 0.7:
            self.mount = candidate

    def _finish(self):
        reading, seconds = self.probe
        obs = self.pending.result()
        self.pending = None
        if obs is None:
            self.reason = "Need clearer pavement"
            return
        if self.mount is not None:
            # A large persistent yaw change can occur without changing gravity.
            pitch, yaw = np.degrees(angles(obs.focus, reading.tilt[1]))
            mismatch = (
                abs(yaw - self.mount.yaw_left_deg) > 5
                or abs(pitch - self.mount.pitch_up_deg) > 5
                or abs(math.degrees(reading.tilt[1]) - self.mount.roll_deg) > 6
                or abs(obs.height - self.mount.height_m) > 0.45
            )
            self.disagreements = self.disagreements + 1 if mismatch else 0
            if self.disagreements >= 3:
                self.reset()
                self.reason = "Mount changed"
            return
        self.samples.append((reading.time, reading.tilt, obs))
        self.seconds = min(TARGET_SECONDS, self.seconds + seconds)
        self.reason = ""
        if self.seconds >= TARGET_SECONDS:
            self._fit()
            if self.mount is None:
                self.reason = "Checking consistency"

    def update(self, image, reading, lens):
        """Return the camera and current lens for drawing, or None while unverified."""
        t = reading.time
        if self.last is not None and not 0 < t - self.last <= 0.5:
            self.reset()
        if self.last is None or not 0 < t - self.last <= 0.15:
            self.anchor = self.block = None
        self.last = t
        if lens is None:
            self.anchor = self.block = None
            self.reason = "Waiting for lens data"
            return None
        try:
            k = lens_parameters(self.base, image.shape, lens["intrinsics_px"])
        except ValueError:
            self.anchor = self.block = None
            self.reason = "Invalid lens data"
            return None
        identity = (reading.generation, image.shape[:2], lens["rotation_deg"])
        if identity != self.identity:
            self.reset()
            self.identity = identity
        if self.pending is not None and self.pending.done():
            self._finish()
        if reading.pause:
            self.anchor = self.block = None
            self.reason = reading.pause
        else:
            self._collect(image, reading, k)
        if self.mount is not None and reading.motion_valid:
            self.reason = ""
            return self.mount, k
        return None

    def _collect(self, image, reading, k):
        t = reading.time
        if self.block is None:
            self.block = t
        if self.anchor is None:
            if self.pending is None and t >= self.next_probe:
                self.anchor = (reading, k, image.copy())
                self.next_probe = t + PROBE_PERIOD - 1e-6
            return
        first, k0, frame = self.anchor
        dt = t - first.time
        travel = dt * (reading.speed + first.speed) / 2
        spin = np.subtract(reading.rotation, first.rotation)
        if (
            dt > 0.35
            or travel > 2.0
            or abs(spin[1]) > math.radians(3.5) * dt
            or np.linalg.norm(spin) > math.radians(1)
        ):
            self.anchor = self.block = None
            self.reason = "Waiting for straight travel"
            return
        if travel < 1.0:
            return
        self.anchor = None
        self.pending = self.executor.submit(
            self.observer, frame, image.copy(), k0, k, spin, travel, first.tilt
        )
        self.probe = (first, min(t - self.block, PROBE_PERIOD + 0.05))
        self.block = t

    def report(self):
        state = "ready" if self.mount is not None and not self.reason else "collecting"
        return dict(
            state=state,
            suitable_s=round(self.seconds, 3),
            reason=self.reason,
            pairs=len(self.samples),
            check_error_px=self.error,
            mount=asdict(self.mount) if state == "ready" else None,
        )
