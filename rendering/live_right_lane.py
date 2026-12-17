"""Preview the rightmost visible lane ahead with a persistent continue-straight cue."""

import argparse
import time

import cv2
import numpy as np

from navigation import BLUE, WORK_SIZE
from yolop import create_session, predict_masks

WIDTH, HEIGHT = WORK_SIZE
NEAR, FAR = int(HEIGHT * 0.85), int(HEIGHT * 0.69)


def right_lane_seed(road, lanes):
    """Find adjacent markings bounding a road-supported lane at or right of the car."""
    foreground = lanes.copy()
    foreground[: int(HEIGHT * 0.54)] = 0
    segments = cv2.HoughLinesP(foreground, 1, np.pi / 180, 14, minLineLength=20, maxLineGap=12)
    if segments is None:
        return None
    lines = []
    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        if abs(y2 - y1) < 12 or max(y1, y2) < FAR or min(y1, y2) > FAR + 16:
            continue
        slope = (x2 - x1) / (y2 - y1)
        if abs(slope) <= 4:
            lines.append((x1 + slope * (NEAR - y1), x1 + slope * (FAR - y1)))
    # Collapse multiple segments from a single painted marking.
    groups = []
    for line in sorted(lines):
        if not groups or abs(line[0] - groups[-1][0][0]) > 14:
            groups.append([])
        groups[-1].append(line)
    borders = [np.median(group, axis=0) for group in groups]
    for left, right in reversed(list(zip(borders, borders[1:]))):
        widths = right - left
        mid = (right + left) / 2
        if not (
            0.15 * WIDTH < widths[0] < WIDTH
            and 0.12 * widths[0] < widths[1] < 0.92 * widths[0]
            and right[0] > WIDTH / 2
            and 0 < mid[0] < WIDTH
        ):
            continue
        # Reject a diverging shoulder outside the predicted drivable surface.
        supported = True
        for row in (FAR, (NEAR + FAR) // 2, NEAR):
            t = (row - NEAR) / (FAR - NEAR)
            a, b = (edge[0] + t * (edge[1] - edge[0]) for edge in (left, right))
            probes = np.rint(np.linspace(a, b, 9)[1:-1]).astype(int)
            valid = (probes >= 0) & (probes < WIDTH)
            if np.count_nonzero(valid) < 4 or np.mean(road[row, probes[valid]] != 0) < 0.8:
                supported = False
                break
        if supported:
            return np.array([left, right])
    return None


def marked_path(road, lanes):
    edges = right_lane_seed(road, lanes)
    if edges is None:
        return None
    slope = (edges[:, 0] - edges[:, 1]) / (NEAR - FAR)
    sides = edges[:, 0].copy()
    rows = []
    # Extend toward the hood only while the center is on visible pavement.
    for y in range(NEAR, HEIGHT):
        pair = sides + slope * (y - NEAR)
        x = round(pair.mean())
        if not 0 <= x < WIDTH or not road[y, x]:
            break
        rows.append((y, *pair))
    rows.reverse()
    for y in range(NEAR - 1, 0, -1):
        sides -= slope
        if y < FAR:
            radius = int(np.clip((sides[1] - sides[0]) * 0.10, 1, 6))
            for i in range(2):
                lo = max(0, round(sides[i]) - radius)
                hi = min(WIDTH, round(sides[i]) + radius + 1)
                if lo >= hi:
                    continue
                hits = np.flatnonzero(lanes[y, lo:hi])
                if hits.size:
                    shift = (np.median(hits) + lo - sides[i]) * 0.4
                    sides[i] += shift
                    slope[i] = np.clip(slope[i] - 0.1 * shift, -4, 4)
        x = round(sides.mean())
        if sides[1] - sides[0] < 2 or not 0 <= x < WIDTH or not road[y, x]:
            break
        rows.append((y, *sides))
    if not rows or rows[-1][0] > FAR or rows[0][0] < NEAR:
        return None
    # Corresponding points allow blending observations of different visible lengths.
    rows = np.array(rows[::-1])
    ys = np.linspace(rows[0, 0], rows[-1, 0], 32)
    return np.column_stack((ys, *(np.interp(ys, rows[:, 0], side) for side in rows[:, 1:].T)))


def road_path(road, anchor=None):
    """Trace the connected pavement ahead and follow its right-hand portion."""
    # Remove isolated speckles while preserving breaks between separate roads.
    surface = cv2.medianBlur(road, 5)
    y0 = NEAR if anchor is None else round(anchor[0, 0])
    x = WIDTH / 2 if anchor is None else anchor[0, 1:].mean()
    rows = []
    previous = None
    fraction = 0.5
    offset = fraction / 2
    for y in range(y0, 0, -1):
        transitions = np.flatnonzero(np.diff(np.r_[False, surface[y] != 0, False]))
        spans = transitions.reshape(-1, 2)
        if previous is None:
            matches = [(a, b) for a, b in spans if a <= x < b]
        else:
            lo, hi = previous
            matches = [(a, b) for a, b in spans if min(b, hi) > max(a, lo)]
            # Stop at a split large enough to represent distinct continuations.
            matches = [(a, b) for a, b in matches if b - a >= max(4, (hi - lo) * 0.22)]
        if len(matches) != 1:
            break
        a, b = matches[0]
        width = b - a
        if width < 5 or (
            previous is not None and abs(width - (hi - lo)) > max(15, 0.32 * (hi - lo))
        ):
            break
        if previous is None and anchor is not None:
            # Carry the marked lane's placement into the unmarked curve.
            fraction = np.clip((anchor[0, 2] - anchor[0, 1]) / width, 0.1, 1)
            offset = np.clip((b - x) / width, fraction / 2, 1 - fraction / 2)
        center = b - offset * width
        if rows and abs(center - (rows[-1][1] + rows[-1][2]) / 2) > 4:
            break
        rows.append((y, center - fraction * width / 2, center + fraction * width / 2))
        previous = (a, b)

    if len(rows) < 9:
        return anchor
    if anchor is None:
        # An intersection or a featureless full-frame mask gives no direction.
        if rows[-1][0] > FAR or rows[-1][2] - rows[-1][1] > 0.75 * (rows[0][2] - rows[0][1]):
            return None
        # Continue toward the camera along the same connected road.
        near_rows = []
        x = (rows[0][1] + rows[0][2]) / 2
        for y in range(NEAR + 1, HEIGHT):
            if not 0 <= round(x) < WIDTH or not surface[y, round(x)]:
                break
            occupied = surface[y] != 0
            gaps = np.flatnonzero(~occupied)
            left = gaps[gaps < x]
            right = gaps[gaps > x]
            a = left[-1] + 1 if left.size else 0
            b = right[0] if right.size else WIDTH
            center = b - offset * (b - a)
            if abs(center - x) > 4:
                break
            x = center
            near_rows.append((y, b - fraction * (b - a), b))
        rows = near_rows[::-1] + rows
    else:
        rows = list(anchor[:0:-1]) + rows
    rows = np.array(rows[::-1])
    ys = np.linspace(rows[0, 0], rows[-1, 0], 32)
    sides = []
    for side in rows[:, 1:].T:
        smooth = np.convolve(np.pad(side, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        sides.append(np.interp(ys, rows[:, 0], smooth))
    return np.column_stack((ys, *sides))


def measure(road, lanes):
    road, lanes = (
        cv2.resize(mask, WORK_SIZE, interpolation=cv2.INTER_NEAREST) for mask in (road, lanes)
    )
    return road_path(road, marked_path(road, lanes))


def close_paths(a, b):
    # Compare both borders at a common image row even if the visible lengths differ.
    return all(
        abs(np.interp(NEAR, a[:, 0], a[:, i]) - np.interp(NEAR, b[:, 0], b[:, i])) < WIDTH * 0.14
        for i in (1, 2)
    )


class LaneTracker:
    def __init__(self):
        self.path = None
        self.pending = None
        self.last_seen = -np.inf

    def update(self, measurement, now):
        age = now - self.last_seen
        if age >= 1.5:
            self.path = None
        if measurement is None:
            self.pending = None
        elif self.path is None:
            self.path = measurement
            self.last_seen = now
            self.pending = None
        elif close_paths(self.path, measurement):
            weight = 1 - np.exp(-age / 0.14)
            self.path = self.path + weight * (measurement - self.path)
            self.last_seen = now
            self.pending = None
        elif self.pending is not None and close_paths(self.pending, measurement):
            self.path = measurement
            self.last_seen = now
            self.pending = None
        else:
            self.pending = measurement
        return self.path, float(np.clip((1.5 - (now - self.last_seen)) / 0.7, 0, 1))


def draw(frame, path, opacity):
    if path is None:
        return frame
    y, left, right = path.T
    center = (left + right) / 2
    half = (right - left) * 0.08
    scale = np.array([frame.shape[1] / WIDTH, frame.shape[0] / HEIGHT])

    def points(x):
        return np.rint(np.column_stack((x, y)) * scale).astype(np.int32)

    overlay = frame.copy()
    ribbon = np.vstack((points(center - half), points(center + half)[::-1]))
    cv2.fillPoly(overlay, [ribbon], BLUE, cv2.LINE_AA)
    thickness = max(1, round(frame.shape[1] / 400))
    cv2.polylines(
        overlay, [points(left), points(right)], False, (0, 220, 255), thickness, cv2.LINE_AA
    )
    return cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="macOS camera index")
    args = parser.parse_args()
    session = create_session()
    tracker = LaneTracker()
    camera = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    title = "Right lane"
    try:
        if not camera.isOpened():
            raise SystemExit("Check camera permission and the --camera index.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Camera feed stopped.")
            observation = measure(*predict_masks(session, frame))
            path, opacity = tracker.update(observation, time.monotonic())
            cv2.imshow(title, draw(frame, path, opacity))
            if (
                cv2.waitKey(1) in (27, ord("q"))
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
