"""Estimate straight-lane alignment from paired, converging paint stripes."""

import cv2
import numpy as np

# Fit in a fixed analysis image. Each boundary is represented by x at two rows.
WIDTH, HEIGHT = 640, 360
FAR, NEAR = 220, 300
ROWS = np.array([FAR, NEAR])


def paint_points(frame):
    """Mask thin white/yellow stripes brighter than pavement on both sides."""
    top, bottom = 203, 311
    band = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)[top:bottom]
    b, g, r = cv2.split(band)
    light = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.int16)
    # Yellow on sunlit asphalt can have little grayscale contrast.
    light += cv2.subtract(r, b).astype(np.int16) // 2
    edges = np.zeros_like(light, dtype=bool)
    for gap in (6, 12):
        background = np.maximum(light[:, : -2 * gap], light[:, 2 * gap :])
        edges[:, gap:-gap] |= light[:, gap:-gap] > background + 15
    edges &= (g > 75) & (g >= 0.72 * r)
    return edges.astype(np.uint8), top


def lane_pair(frame, *, dashes=False):
    """Fit both paint stripes. Short dashes require a separate temporal check."""
    paint, top = paint_points(frame)
    votes, length, span, support = (13, 20, 12, 16) if dashes else (22, 37, 23, 36)
    segments = cv2.HoughLinesP(paint, 1, np.pi / 180, votes, minLineLength=length, maxLineGap=8)
    if segments is None:
        return None
    ys, xs = np.nonzero(paint)
    ys += top
    sides = [[], []]
    for x0, y0, x1, y1 in segments.reshape(-1, 4):
        if abs(y1 - y0) < span:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if not 0.45 < abs(slope) < 2.4:
            continue
        side = int(slope > 0)
        x = x0 + (ROWS - top - y0) * slope
        if (x[1] - WIDTH / 2) * np.sign(slope) < 25:
            continue
        # Count unique supported scan lines, not pixels in a thick marking.
        near = abs(xs - (x[0] + slope * (ys - FAR))) < 5
        lines = np.unique(ys[near])
        if len(lines) < support:
            continue
        fit = np.polyfit(ys[near], xs[near], 1)
        x = np.polyval(fit, ROWS)
        sides[side].append((len(lines), x))
    best, pair = 0, None
    for nl, left in sides[0]:
        for nr, right in sides[1]:
            width = right - left
            if not 175 < width[1] < 435 or not 1.65 < (width[1] - width[0]) / (NEAR - FAR) < 3.85:
                continue
            if not 10 < width[0] < (0.65 if dashes else 0.55) * width[1]:
                continue
            mid = (left + right) / 2
            if abs(mid[0] - WIDTH / 2) > 100 or abs(mid[1] - WIDTH / 2) > 120:
                continue
            score = min(nl, 85) + min(nr, 85) - 0.25 * abs(width[1] - 260)
            if score > best:
                best, pair = score, (left, right, nl, nr, paint, top)
    return pair


def lane_center(frame):
    """Return the lane midpoint at FAR and NEAR, or None on ambiguous evidence."""
    pair = lane_pair(frame)
    if pair is not None:
        return (pair[0] + pair[1]) / 2


def straight_weight(track):
    """Only trust lane alignment while travelling straight with room ahead."""
    speed = np.gradient(track.distance, track.time)
    turns = np.zeros(len(track.time))
    for metres in (4, 8, 12, 16, 20, 24):
        future = np.interp(track.distance + metres, track.distance, track.heading)
        turns = np.maximum(turns, np.abs(np.degrees(future - track.heading)))
    return (
        np.clip((7 - turns) / 4, 0, 1)
        * np.clip((speed - 2) / 3, 0, 1)
        * np.clip((track.distance[-1] - track.distance - 10) / 10, 0, 1)
        * track.valid
    )


def smooth_centers(measurements):
    """Reject one-frame lines and fade back to the recorded path across gaps."""
    estimates = np.zeros((len(measurements), 3))
    for i in range(len(measurements)):
        window = measurements[max(0, i - 3) : i + 4]
        values = window[np.isfinite(window).all(axis=1)]
        if len(values) < 3:
            continue
        center = np.median(values, axis=0)
        inliers = values[np.all(abs(values - center) < [12, 20], axis=1)]
        if len(inliers) >= 3:
            estimates[i, :2] = np.median(inliers, axis=0)
            estimates[i, 2] = min(1.0, (len(inliers) - 2) / 3)
    # Smooth confidence and coordinates together, without pulling x toward zero.
    kernel = np.array([1, 2, 3, 2, 1]) / 9.0
    estimates[:, :2] *= estimates[:, 2:]
    for col in estimates.T:
        col[:] = np.convolve(np.pad(col, 2, mode="edge"), kernel, mode="valid")
    return estimates


def estimate_lanes(video, track, start, stop):
    """Use the same temporal neighborhood for full drives and trimmed clips."""
    weight = straight_weight(track)
    step = 5
    first = max(0, start // step - 6) * step
    indices = np.arange(first, min(len(weight), stop + 6 * step), step)
    centers = np.full((len(indices), 2), np.nan)
    reader = cv2.VideoCapture(str(video))
    try:
        previous = -1
        for pos, index in enumerate(indices):
            if weight[index] == 0:
                continue
            if index - previous > 40:
                reader.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            else:
                for _ in range(index - previous - 1):
                    reader.grab()
            ok, image = reader.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} for lane alignment")
            previous = index
            pair = lane_center(image)
            if pair is not None:
                centers[pos] = pair
    finally:
        reader.release()
    samples = smooth_centers(centers)
    result = np.column_stack([np.interp(np.arange(start, stop), indices, col) for col in samples.T])
    result[:, :2] /= np.maximum(result[:, 2:], 1e-6)
    result[:, 2] *= weight[start:stop]
    return result


def align_projection(xy, distances, shape, alignment):
    """Adjust horizontal offset and angle without replacing future curvature."""
    if alignment is None or alignment[2] <= 0:
        return
    h, w = shape[:2]
    rows = ROWS * h / HEIGHT
    close = xy[(distances >= 1.0) & (distances <= 24.0)]
    if len(close) < 2 or close[0, 1] < rows[1]:
        return
    # Camera tilt can put the far reference row above the visible road.
    # Compare both lines at the same depths within the projected segment.
    far = max(rows[0], close[-1, 1])
    span = rows[1] - far
    if span < 0.1 * h:
        return
    projected = np.interp([far, rows[1]], close[::-1, 1], close[::-1, 0])
    target = np.interp([far, rows[1]], rows, alignment[:2]) * w / WIDTH
    delta = target - projected
    # Do not lock onto a neighboring lane or an implausibly angled pair.
    error = max(np.max(abs(delta)), abs(delta[1] - delta[0])) / w
    strength = 0.95 * alignment[2] * np.clip((0.105 - error) / 0.045, 0, 1)
    along = np.clip((xy[:, 1] - far) / span, -0.42, 1.35)
    correction = delta[0] + along * (delta[1] - delta[0])
    xy[:, 0] += strength * np.clip(correction, -0.07 * w, 0.07 * w)
