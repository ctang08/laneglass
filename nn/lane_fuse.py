"""Route-conditioned attention over lane evidence in a sparse ground-plane view."""

from copy import deepcopy

import cv2
import numpy as np
import torch
from torch import nn

from .ipm import GroundGrid
from .ribbon_net import DISTANCES, RoadGraph, bound_corrections, sample

GROUND = GroundGrid()
STATIONS = DISTANCES[DISTANCES <= GROUND.forward_m]
OFFSETS = np.linspace(-4, 4, 17)


def line_maps(lines):
    """Keep lane identities separate and leave gaps when anchors are missing."""
    maps = np.zeros((4, 180, 320), np.float32)
    for canvas, line in zip(maps, lines):
        points = np.rint(line[:, :2] * [320, 180]).astype(np.int32)
        idx = np.flatnonzero(line[:, 2])
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) >= 2:
                cv2.polylines(canvas, [points[run]], False, float(line[run, 2].mean()), 3)
    return maps.transpose(1, 2, 0)


def ground_samples(path, camera, lines, rgb, surfaces, vehicles):
    """Inverse perspective sampling at 5–25 m, on perpendiculars to the plan."""
    centers = sample(path)[: len(STATIONS)]
    step = np.diff(centers, axis=0, prepend=np.zeros((1, 2)))
    normals = (
        step[:, ::-1] * [1, -1] / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
    )
    points = centers[:, None] + normals[:, None] * OFFSETS[None, :, None]
    right, forward = points.reshape(-1, 2).T
    uv, depth, _ = camera.project(vehicles.shape, right, forward)
    h, w = vehicles.shape
    covered = (
        (np.repeat(STATIONS, len(OFFSETS)) <= path[0][-1])
        & (abs(right) <= GROUND.width_m / 2)
        & (forward > 0)
        & (forward <= GROUND.forward_m)
        & (depth > 0.1)
        & (uv >= 0).all(1)
        & (uv <= [w - 1, h - 1]).all(1)
    )
    grid = uv.astype(np.float32)[:, None, :]

    def read(image, method=cv2.INTER_LINEAR):
        return cv2.remap(image, grid, None, method).reshape(len(uv), -1)

    blocked = read(vehicles, cv2.INTER_NEAREST).astype(bool)
    color = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    # Four boundary channels, RGB, pavement, paint and two metric coordinates.
    features = np.hstack(
        [
            read(line_maps(lines)),
            read(color) / 255.0,
            read(surfaces.transpose(1, 2, 0)),
            np.tile(OFFSETS / 4, len(STATIONS))[:, None],
            np.repeat(STATIONS / GROUND.forward_m, len(OFFSETS))[:, None],
        ]
    )
    return np.hstack([features, covered[:, None], blocked]).astype(np.float32)


class LaneFuse(nn.Module):
    """Inputs include frozen image and route features. Outputs are RibbonNet angles."""

    def __init__(self, imu):
        super().__init__()
        self.imu = deepcopy(imu).requires_grad_(False)
        self.graph = RoadGraph()
        self.route = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 16), nn.SiLU())
        self.query = nn.Linear(24 + 16 + 16, 24)
        self.visual = nn.Sequential(nn.Linear(11, 24), nn.SiLU(), nn.Linear(24, 24))
        self.attend = nn.MultiheadAttention(24, 3, batch_first=True)
        self.gate = nn.Linear(48, 24)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, nodes, arms, route, motion, ground):
        h = self.graph(nodes, arms)
        _, state = self.imu(motion)
        context = torch.cat([state[0], self.route(route)], -1)
        q = self.query(torch.cat([h, context[:, None].expand(-1, h.size(1), -1)], -1))
        visible = (ground[..., -2] > 0) & (ground[..., -1] == 0)
        image = self.visual(ground[..., :-2])
        # A zero fallback prevents all-masked softmax on an occluded approach.
        empty = ~visible.any(1)
        padding = ~visible
        padding[empty, 0] = False
        image = image.masked_fill(~visible[..., None], 0)
        attended, _ = self.attend(q, image, image, key_padding_mask=padding, need_weights=False)
        attended = attended.masked_fill(empty[:, None, None], 0)
        gate = self.gate(torch.cat([q, attended], -1)).sigmoid()
        raw = self.head(torch.cat([q, gate * attended], -1)).squeeze(-1)
        return bound_corrections(nodes, raw)
