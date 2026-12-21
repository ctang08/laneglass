"""Offline pavement odometry for phone video and Mini. No route or map input."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from mount_calibration import direction
from replay_navigation import lens_parameters

TRACK_WIDTH = 640
MAX_GAP = 0.150
MAX_FRAMES = 4
MAX_TRAVEL = 1.25  # metres between tracking frames, unless one frame already exceeds it


def local(delta, heading):
    """East/north displacement to right/forward, heading clockwise from north."""
    e, n = np.moveaxis(delta, -1, 0)
    c, s = np.cos(heading), np.sin(heading)
    return np.stack((e * c - n * s, e * s + n * c), axis=-1)


def ground_matrix(camera, shape, lens):
    """Right, forward, homogeneous 1 to image pixels, on a locally level road."""
    f, d = direction(*np.radians([camera.pitch_up_deg, camera.roll_deg, camera.yaw_left_deg]))
    fx, fy, x, y = lens_parameters(camera, shape, lens)
    k = np.array([[fx, 0, x], [0, fy, y], [0, 0, 1]])
    return k @ np.column_stack((np.cross(d, f), f, camera.height_m * d))


def ground(points, inverse):
    rays = points @ inverse[:, :2].T + inverse[:, 2]
    return rays[:, :2] / np.maximum(rays[:, 2:], 1e-8)


def correspondence(early, late, mask):
    """Track pavement corners backwards from the later frame, then verify the return."""
    h, w = late.shape
    region = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    region[: int(0.51 * h)] = 0
    region[int(0.89 * h) :] = 0
    end = cv2.goodFeaturesToTrack(late, 180, 0.004, 7, mask=region, blockSize=5)
    if end is None:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0
    options = dict(winSize=(19, 19), maxLevel=3)
    start, ok, err = cv2.calcOpticalFlowPyrLK(late, early, end, None, **options)
    check, rev, _ = cv2.calcOpticalFlowPyrLK(early, late, start, None, **options)
    error = np.linalg.norm(check[:, 0] - end[:, 0], axis=1)
    p = start[:, 0]
    found = (ok & rev).ravel().astype(bool) & (err.ravel() < 26)
    found &= (p > 2).all(1) & (p < [w - 2, 0.91 * h]).all(1)
    good = found & (error < 1.25)
    return p[good], end[good, 0], error[good], int(found.sum())


def rigid_motion(early, late, prior, yaw):
    """Find the later camera origin and heading in the earlier vehicle frame.

    For a static landmark p0 = translation + R(delta_yaw) p1. Use the sensor
    prior for association, then solve a robust planar rigid fit on pavement.
    """
    xy = np.stack((early, late))
    valid = ((xy[..., 1] > 2) & (xy[..., 1] < 20) & (abs(xy[..., 0]) < 6)).all(0)
    residual = early - local(late, -yaw) - prior
    valid &= np.linalg.norm(residual, axis=1) < 0.45 + 0.35 * np.linalg.norm(prior)
    if valid.sum() < 6:
        return None
    a, b = early[valid], late[valid]
    delta = yaw
    shift = np.median(a - local(b, -delta), axis=0)
    # Ground depth error increases rapidly toward the horizon.
    scale = 0.045 + 0.0016 * b[:, 1] ** 2
    for _ in range(4):
        error = np.linalg.norm(a - local(b, -delta) - shift, axis=1)
        weight = 1 / (scale**2 + error**2)
        ca, cb = (np.average(p, axis=0, weights=weight) for p in (a, b))
        x, y = (a - ca).T
        u, v = (b - cb).T
        delta = np.arctan2(weight @ (x * v - y * u), weight @ (x * u + y * v))
        shift = ca - local(cb, -delta)
    residual = np.linalg.norm(a - local(b, -delta) - shift, axis=1)
    good = residual < 1.8 * scale
    if (
        good.sum() < max(6, 0.55 * len(b))
        or np.ptp(b[good, 0]) < 1.1
        or abs(delta - yaw) > 0.035
        or abs(shift[0] - prior[0]) > 0.22
        or abs(shift[1] - prior[1]) > 0.25 + 0.30 * abs(prior[1])
        or shift[1] < 0.02
    ):
        return None
    return shift, delta, int(good.sum()), float(np.median(residual[good]))


@dataclass
class Edges:
    frame: np.ndarray
    moving: np.ndarray
    found: np.ndarray
    consistent: np.ndarray
    roundtrip_px: np.ndarray
    inliers: np.ndarray
    residual_m: np.ndarray
    translation: np.ndarray
    yaw: np.ndarray

    @classmethod
    def empty(cls, frame):
        n = len(frame) - 1
        return cls(
            frame,
            np.zeros(n, bool),
            np.zeros(n, int),
            np.zeros(n, int),
            np.full(n, np.nan),
            np.zeros(n, int),
            np.full(n, np.nan),
            np.full((n, 2), np.nan),
            np.full(n, np.nan),
        )


def breaks(track):
    return (np.diff(track.time) > MAX_GAP) | ~track.valid[1:] | ~track.valid[:-1]


def tracking_frames(distance):
    """Shorten optical flow baselines at highway speed. Always visit the last frame."""
    starts = np.arange(len(distance))
    end = np.searchsorted(distance, distance + MAX_TRAVEL, side="right") - 1
    end = np.clip(end, starts + 1, starts + MAX_FRAMES)
    frames = [0]
    while frames[-1] < len(distance) - 1:
        frames.append(end[frames[-1]])
    return np.asarray(frames)


def measure(video, track, shape, matrices, masks, stride):
    """Read sequentially. Each estimated edge runs from frame[j] to frame[j+1]."""

    def read(prev, i):
        for _ in range(prev, i):
            if not video.grab():
                raise ValueError(f"Video ended before frame {i}")
        ok, img = video.retrieve()
        if not ok:
            raise ValueError(f"Video decode failed at frame {i}")
        return img

    return measure_frames(read, track, shape, matrices, masks, stride)


def measure_frames(read, track, shape, matrices, masks, stride):
    """Run identical pavement tracking on video frames or indexed image files."""
    frames = tracking_frames(track.distance)
    edges = Edges.empty(frames)
    scale = TRACK_WIDTH / shape[1]
    h = round(shape[0] * scale)
    resize = np.array([scale, h / shape[0]])
    inverse = np.linalg.inv(matrices[frames])
    gap = np.r_[0, np.cumsum(breaks(track))]
    prev = -1
    for k, i in enumerate(frames):
        img = read(prev, i)
        if img.shape[:2] != shape:
            raise ValueError(f"Video decode failed at frame {i}")
        gray = cv2.cvtColor(cv2.resize(img, (TRACK_WIDTH, h)), cv2.COLOR_BGR2GRAY)
        j = k - 1
        if k and gap[i] == gap[prev] and track.distance[i] - track.distance[prev] > 0.08:
            edges.moving[j] = True
            # Nearest sampled road mask is only a search region for the corner detector.
            mask = masks[min((i + stride // 2) // stride, len(masks) - 1)]
            p, q, error, found = correspondence(last, gray, mask)
            edges.found[j], edges.consistent[j] = found, len(error)
            if len(error):
                edges.roundtrip_px[j] = np.median(error)
            a = ground((p + 0.5) / resize - 0.5, inverse[j])
            b = ground((q + 0.5) / resize - 0.5, inverse[k])
            prior = local(track.xy[i] - track.xy[prev], track.heading[prev])
            fit = rigid_motion(a, b, prior, track.heading[i] - track.heading[prev])
            if fit is not None:
                edges.translation[j], edges.yaw[j], edges.inliers[j], edges.residual_m[j] = fit
        prev, last = i, gray
    return edges


def anchored(cumulative, distance, radius):
    """Remove slow accumulated VO drift independently on each continuous segment."""
    # Symmetric Hann smoothing on a regular distance grid gives no extra weight to stops.
    s = distance - distance[0]
    grid = np.arange(0, s[-1] + 1)
    kernel = np.hanning(2 * radius + 1)
    sampled = np.interp(grid, s, cumulative)
    drift = np.convolve(np.pad(sampled, radius, mode="edge"), kernel / kernel.sum(), mode="valid")
    return cumulative - np.interp(s, grid, drift)


def fuse(track, edges):
    """Blend reliable metric visual increments into the offline GPS/IMU trajectory."""
    i, j = edges.frame[:-1], edges.frame[1:]
    ds = np.diff(track.distance)
    travel = track.distance[j] - track.distance[i]
    accepted = edges.inliers > 0
    # Conservative bounded gains, not calibrated posterior probabilities.
    gain = np.minimum(1, edges.inliers / 18) / (1 + np.nan_to_num(edges.residual_m) / 0.10)
    prior = local(track.xy[j] - track.xy[i], track.heading[i])
    delta = np.where(accepted[:, None], edges.translation - prior, 0)
    dyaw = np.where(accepted, edges.yaw - (track.heading[j] - track.heading[i]), 0)
    index = np.repeat(np.arange(len(i)), j - i)
    fraction = ds / np.maximum(travel[index], 1e-6)
    change = (0.55 * gain[:, None] * delta)[index] * fraction[:, None]
    turn = (0.20 * gain * dyaw)[index] * fraction
    heading, xy = track.heading.copy(), track.xy.copy()
    cuts = np.r_[0, np.flatnonzero(breaks(track)) + 1, len(xy)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            continue
        part = slice(a, b - 1)
        s = track.distance[a:b]
        theta = anchored(np.r_[0, np.cumsum(turn[part])], s, 40)
        heading[a:b] += theta
        # Preserve the sensor solution where there is no visual information.
        base = np.diff(track.xy[a:b], axis=0)
        updated = local(base, -theta[:-1]) + local(change[part], -heading[part])
        drift = np.vstack((np.zeros(2), (updated - base).cumsum(axis=0)))
        xy[a:b] += np.column_stack([anchored(col, s, 60) for col in drift.T])
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    length[ds <= 0] = 0
    distance = np.r_[0, np.cumsum(length)]
    visual_distance = np.r_[0, np.cumsum(length * accepted[index])]
    return replace(track, xy=xy, heading=heading, distance=distance), visual_distance
