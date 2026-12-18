"""Causal lane evidence for the preview and recorder. Never a verified lane label."""

from collections import deque

import cv2
import numpy as np

from lane_alignment import FAR, HEIGHT, NEAR, WIDTH, lane_pair

DECISIONS = {"fork", "keep", "turn", "off ramp", "on ramp", "merge", "end of road", "continue"}


def lane_context(nav, t):
    """Keep the current road width separate from the approach at the next decision."""
    if nav.status(t) != "matched":
        return {}
    prop = nav.route.geojson.get("properties", {})
    dist = nav.route.vertex_dist
    result = {}
    for section in prop.get("lane_sections", []):
        if dist[section["start"]] <= nav.progress < dist[section["end"]]:
            result["count"] = section["count"]
            break
    for j in prop.get("junctions", []):
        if j.get("kind") not in DECISIONS:
            continue
        ahead = float(dist[j["vertex"]] - nav.progress)
        if ahead <= 0:
            continue
        if ahead > 1000:
            break
        lanes = j.get("lanes", [])
        valid = [i for i, lane in enumerate(lanes, 1) if lane.get("valid") is True]
        active = [i for i in valid if lanes[i - 1].get("active") is True]
        result.update(vertex=j["vertex"], kind=j["kind"], modifier=j.get("modifier", ""),
                      distance_m=round(ahead, 2), approach_count=len(lanes) or None,
                      valid=valid, active=active)
        break
    return result


def paint_evidence(image):
    """Coordinates are x at rows 220 and 300 of a 640x360 analysis image."""
    pair = lane_pair(image, dashes=True)
    if pair is None:
        return None
    left, right, nl, nr, paint, top = pair
    # Project neighbouring stripes from the measured lane width. Require a
    # contiguous run in a narrow band, and stop counting at the first gap.
    y = np.arange(top, top + len(paint))
    frac = (y - FAR) / (NEAR - FAR)
    lx, rx = [x[0] + frac * (x[1] - x[0]) for x in (left, right)]
    width = rx - lx
    offsets = np.arange(-6, 7)
    rows = np.arange(len(paint))[:, None]

    def neighbours(edge, sign):
        for n in range(1, 5):
            pos = edge + sign * n * width
            inside = (pos >= 7) & (pos < WIDTH - 7) & (width >= 38)
            xs = np.rint(pos[:, None]).astype(int) + offsets
            hits = paint[rows, xs.clip(0, WIDTH-1)].any(axis=1) & inside
            if np.convolve(hits, np.ones(12), "valid").max() < 9:
                return n - 1
        return 4

    band = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)[y]
    xs = (np.rint(lx[:, None]).astype(int) + offsets).clip(0, WIDTH-1)
    b, g, r = band[rows, xs].astype(int).transpose(2, 0, 1)
    yellow = ((r - b > 45) & (g - b > 22) & (paint[rows, xs] > 0)).any(axis=1)
    return dict(left=left.round(2).tolist(), right=right.round(2).tolist(),
                support=[nl, nr], adjacent=[neighbours(lx, -1), neighbours(rx, 1)],
                yellow_left=bool(yellow.sum() > 0.55 * nl))


def candidate(paint, count):
    """Weak hypotheses only. GPS lateral distance and exit side are never inputs."""
    if not count:
        return None
    left, right = paint["adjacent"]
    nl, nr = paint["support"]
    if left + right >= count:
        return None
    if paint["yellow_left"] and nl >= 55:
        return None if left else (1, "yellow edge")
    if left + right == count - 1:
        return (left + 1, "visible boundaries")
    # On a wide carriageway a solid outside line opposite broken paint is
    # useful but can also border an exit-only lane. Keep the source explicit.
    if count > 1 and not right and nr >= 69 and nl <= 39 and not paint["yellow_left"]:
        return (count, "possible right edge")
    return None


class PaintTracker:
    """Fit a lane using recent, mutually consistent observations on straight roads."""

    def __init__(self):
        self.recent = deque(maxlen=7)
        self.last_sample = self.key = None
        self.alignment = self.estimate = self.measurement = None

    def update(self, i, image, ahead, speed, context=None, t=None):
        t = i / 30 if t is None else t
        context = context or {}
        count = context.get("count")
        key = count, context.get("vertex")
        self.measurement = None
        if self.key != key or (self.last_sample is not None and not 0 <= t-self.last_sample <= 0.35):
            self.__init__()
            self.key = key
        weight = 0.0
        if ahead is not None and speed >= 2:
            s, x, y = ahead
            k = np.searchsorted(s, 24.0)
            angles = np.arctan2(np.diff(x[:k]), np.diff(y[:k]))
            if len(angles):
                weight = np.clip((9 - np.degrees(np.ptp(np.unwrap(angles)))) / 6, 0.0, 1.0)
        if not weight:
            self.recent.clear()
            self.estimate = self.alignment = None
        if self.last_sample is None or t - self.last_sample >= 0.12:
            self.last_sample = t
            self.measurement = paint_evidence(image)
            self.estimate = self.alignment = None
            if not weight:
                return
            obs = self.measurement
            if obs is None:
                self.recent.append(None)
                return
            lines = np.array([obs["left"], obs["right"]])
            vote = candidate(obs, count)
            self.recent.append((lines, vote))
            same = [r for r in self.recent if r is not None and
                    np.all(abs(lines - r[0]) < [16, 27])]
            if len(same) >= 3:
                center = np.median([r[0] for r in same], axis=0).mean(axis=0)
                self.alignment = np.r_[center, min(1.0, (len(same)-2)/3)]
            if vote and weight >= 0.75:
                votes = [r[1] for r in same if r[1]]
                if len(votes) >= 4 and all(v[0] == vote[0] for v in votes):
                    self.estimate = dict(index=vote[0], evidence=vote[1], votes=len(votes))
        if weight < 0.75:
            self.estimate = None
        if self.alignment is not None:
            return self.alignment * [1, 1, weight]


def lane_caption(context, estimate):
    parts = []
    count = context.get("count")
    if count and count > 1:
        parts.append(f"Lane ~{estimate['index']}/{count}" if estimate else f"Lane ?/{count}")
    if "kind" in context:
        action = "exit" if context["kind"] == "off ramp" else context["kind"]
        parts.append(f"{action} {context['modifier']}  {context['distance_m']:.0f} m")
        if context["valid"]:
            choices = ",".join(map(str, context["valid"]))
            parts.append(f"Map lanes {choices} of {context['approach_count']} from left")
    return "   /   ".join(parts)


def limit_branch(path, context, estimate):
    """Avoid drawing into a selected branch from an unknown or inconsistent lane."""
    if path is None or not context.get("valid") or len(context["valid"]) == context["approach_count"]:
        return path
    if (estimate and context.get("count") == context["approach_count"]
            and estimate["index"] in context["valid"]):
        return path
    end = context["distance_m"] - 5
    if path[0][-1] < end:
        return path
    return tuple(axis[path[0] < end] for axis in path) if end >= 3 else None
