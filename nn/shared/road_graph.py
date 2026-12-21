"""Planned road graph inputs, motion history and the shared graph encoder."""

import math
from collections import deque

import numpy as np
import torch
from torch import nn

from planned_route import Navigator, wrap

STEP = 5
HORIZON = 75
DISTANCES = np.arange(STEP, HORIZON + 1, STEP)
N = len(DISTANCES)
ARMS = 6
HISTORY = 24


class MotionNavigator(Navigator):
    """Keep a short, causal IMU history on the same clock as the camera."""

    def __init__(self, route=None):
        super().__init__(route)
        self.history = deque(maxlen=256)
        self.tilt = deque(maxlen=200)

    def motion(self, t, rate, accel, gravity_z=None):
        if gravity_z is not None and math.isfinite(gravity_z):
            self.tilt.append((t, gravity_z))
        while self.tilt and t - self.tilt[0][0] > 1.5:
            self.tilt.popleft()
        super().motion(t, rate, accel)
        self.history.append((t, rate, accel / 4, self.speed / 15))

    def pitch(self):
        if not self.tilt:
            return None
        mean = sum(v for _, v in self.tilt) / len(self.tilt)
        return math.degrees(math.asin(max(-1.0, min(1.0, mean / 9.80665))))

    def window(self, t, *, with_valid=False):
        result = np.zeros((HISTORY, 3), np.float32)
        valid = np.zeros(HISTORY, dtype=bool)
        if self.history:
            samples = np.asarray(self.history)
            times = t - np.arange(HISTORY - 1, -1, -1) * 0.05
            idx = np.searchsorted(samples[:, 0], times, side="right") - 1
            valid = (idx >= 0) & (times - samples[idx, 0] < 0.1)
            result[valid] = samples[idx[valid], 1:]
        window = np.clip(result, -2.0, 2.0)
        return (window, valid) if with_valid else window

    def ahead(self, t):
        return super().ahead(t, HORIZON + 0.25)


def command(junction):
    """Use the router's semantics. A curved segment alone cannot identify a merge."""
    kind = junction.get("kind", "")
    modifier = junction.get("modifier", "")
    side = -1 if "left" in modifier else 1 if "right" in modifier else 0
    if kind == "merge":
        return "merge", side
    if kind in ("fork", "keep"):
        return "keep", side
    if kind in ("turn", "end of road", "off ramp", "on ramp", "continue") and side:
        return "turn", side
    return "", 0


def sample(path):
    s, right, forward = path
    return np.stack([np.interp(DISTANCES, s, axis) for axis in (right, forward)], axis=-1)


def graph(route, progress, heading, path):
    """One node per 5 m. Incident edges encode available roads and chosen branch."""
    points = sample(path)
    steps = np.diff(points, axis=0, prepend=np.zeros((1, 2)))
    theta = np.arctan2(steps[:, 0], steps[:, 1])
    nodes = np.zeros((N, 8), np.float32)
    nodes[:, 0] = DISTANCES / HORIZON
    nodes[:, 1:3] = steps / STEP
    nodes[:, 3] = wrap(np.diff(theta, prepend=0.0))
    nodes[:, 7] = DISTANCES <= path[0][-1]
    arms = np.zeros((N, ARMS, 5), np.float32)
    hint = ""
    for j in route.geojson.get("properties", {}).get("junctions", []):
        ds = route.vertex_dist[j["vertex"]] - progress
        if not 0 < ds <= min(path[0][-1], HORIZON):
            continue
        index = math.ceil(ds / STEP) - 1
        kind, side = command(j)
        if kind:
            nodes[index, {"turn": 4, "keep": 5, "merge": 6}[kind]] = side or 0.5
            if not hint:
                direction = {-1: " LEFT", 1: " RIGHT", 0: ""}[side]
                hint = f"{kind.upper()}{direction}   {ds:.0f} m"
        order = [j["outgoing"]] + [
            i for i in range(len(j["bearings"])) if i not in (j["incoming"], j["outgoing"])
        ]
        for k, edge in enumerate(order[:ARMS]):
            angle = math.radians(j["bearings"][edge]) - heading
            arms[index, k] = [math.sin(angle), math.cos(angle), k == 0, j["allowed"][edge], 1.0]
    nodes *= nodes[:, -1:]
    return nodes, arms, hint


class RoadGraph(nn.Module):
    """Aggregate intersection spokes, then pass messages along directed route edges."""

    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(4, 12), nn.SiLU())
        self.node = nn.Linear(19, 24)
        self.layers = nn.ModuleList([nn.Linear(72, 24) for _ in range(2)])

    def forward(self, nodes, arms):
        neighbors = (self.edge(arms[..., :4]) * arms[..., 4:]).sum(dim=2)
        valid = nodes[..., 7:]
        h = torch.nn.functional.silu(self.node(torch.cat([nodes[..., :7], neighbors], -1))) * valid
        pad = torch.zeros_like(h[:, :1])
        for layer in self.layers:
            prev = torch.cat([pad, h[:, :-1]], 1)
            nxt = torch.cat([h[:, 1:], pad], 1)
            h = (h + torch.nn.functional.silu(layer(torch.cat([prev, h, nxt], -1)))) * valid
        return h
