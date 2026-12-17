"""Estimate a continue-straight ribbon from YOLOP road and lane masks."""

import cv2
import numpy as np

# Use a fixed working resolution so detection thresholds and cost are camera-independent.
WORK_SIZE = (384, 216)
BLUE = (255, 108, 30)


def lane_boundaries(lanes):
    """Estimate the current lane boundaries at two foreground rows."""
    h, w = lanes.shape
    lanes = lanes.copy()
    lanes[: int(h * 0.54)] = 0
    segments = cv2.HoughLinesP(lanes, 1, np.pi / 180, 16, minLineLength=22, maxLineGap=10)
    if segments is None:
        return None
    near, far = int(h * 0.92), int(h * 0.73)
    sides = [[], []]
    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        if abs(y2 - y1) < 15 or max(y1, y2) < far or min(y1, y2) > far + 10:
            continue
        slope = (x2 - x1) / (y2 - y1)
        bottom = x1 + slope * (near - y1)
        top = x1 + slope * (far - y1)
        if -0.3 * w < bottom < w / 2 and -3.5 < slope < -0.08:
            sides[0].append((bottom, top))
        if w / 2 < bottom < 1.3 * w and 0.08 < slope < 3.5:
            sides[1].append((bottom, top))
    if not all(sides):
        return None
    left, right = max(sides[0]), min(sides[1])
    width = right[0] - left[0]
    if not (0.23 * w < width < 1.15 * w and 0.12 * width < right[1] - left[1] < 0.9 * width):
        return None
    return np.array([left, right]), near, far


def draw_navigation(frame, road, lanes):
    """Draw the ribbon in place, stopping at the first break in visible road."""
    small_road, small_lanes = (
        cv2.resize(mask, WORK_SIZE, interpolation=cv2.INTER_NEAREST) for mask in (road, lanes)
    )
    seed = lane_boundaries(small_lanes)
    if seed is None:
        return False
    bounds, near, far = seed
    h, w = small_road.shape
    slope = (bounds[:, 0] - bounds[:, 1]) / (near - far)

    def ribbon_row(y, sides):
        center = sides.mean()
        half = max(0.6, (sides[1] - sides[0]) * 0.08)
        x1, x2 = round(center - half), round(center + half)
        if x1 < 0 or x2 >= w or not small_road[y, x1 : x2 + 1].all():
            return None
        return x1, x2

    # Start on road near the vehicle, leaving any visible hood uncovered.
    rows = []
    for y in range(near, h):
        span = ribbon_row(y, bounds[:, 0] + slope * (y - near))
        if span is None:
            break
        rows.append((y, *span))
    if not rows:
        return False
    rows.reverse()
    sides = bounds[:, 0].copy()
    for y in range(near - 1, -1, -1):
        sides -= slope
        if y < far:
            # Follow nearby observed markings around bends. Bridge dashed gaps
            # with the local slope until the boundaries converge or road ends.
            width = sides[1] - sides[0]
            if width < 2:
                break
            radius = max(1, min(6, round(width * 0.12)))
            for i in range(2):
                x = round(sides[i])
                lo, hi = max(0, x - radius), min(w, x + radius + 1)
                if lo >= hi:
                    continue
                hits = np.flatnonzero(small_lanes[y, lo:hi])
                if hits.size:
                    correction = 0.45 * (lo + np.median(hits) - sides[i])
                    sides[i] += correction
                    slope[i] = np.clip(slope[i] - 0.12 * correction, -3.5, 3.5)
        if sides[1] - sides[0] < 2:
            break
        span = ribbon_row(y, sides)
        if span is None:
            break
        rows.append((y, *span))
    if rows[-1][0] > far:
        return False

    strip = np.zeros_like(small_road)
    for y, x1, x2 in rows:
        strip[y, x1 : x2 + 1] = 255
    strip = cv2.resize(strip, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    frame[(strip != 0) & (road != 0)] = BLUE
    return True
