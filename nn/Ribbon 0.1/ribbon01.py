"""Single-frame camera-space trajectory mixture for Ribbon 0.1."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from nn.ribbon_net import N, RoadGraph

RGB_SIZE = (192, 108)  # width, height
WIDTH, HEIGHT = 320, 180
MODES = 3


class Prediction(NamedTuple):
    probabilities: torch.Tensor  # B, K (one choice for the entire path)
    paths: torch.Tensor  # B, K, N, 2 in camera grid pixels (column, row)
    x: torch.Tensor  # B, K, N, W
    y: torch.Tensor  # B, K, N, H
    planned: torch.Tensor  # B, N, independent of any target masks

    @classmethod
    def from_logits(cls, logits, nodes):
        scores, x, y = logits
        paths = torch.stack((x.argmax(-1), y.argmax(-1)), -1)
        return cls(scores.softmax(-1), paths, x.softmax(-1), y.softmax(-1), nodes[..., 7].bool())

    def pixels(self):
        """B x N x H x W. Each planned station sums to one, padding to zero."""
        weights = self.probabilities[:, :, None, None]
        rows = (weights * self.y).transpose(1, 2).transpose(2, 3)
        return (rows @ self.x.transpose(1, 2)) * self.planned[..., None, None]


class Ribbon01(nn.Module):
    """Route queries attend to spatial RGB features in the original camera view."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(3, 16, 4, 4),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, 1, 1),
            nn.SiLU(),
        )
        self.position = nn.Parameter(torch.randn(1, 7 * 12, 48) * 0.1)
        self.graph = RoadGraph()
        self.query = nn.Linear(24 + 3, 48)
        self.attention = nn.MultiheadAttention(48, 4, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.score = nn.Linear(64, MODES)
        self.locations = nn.Linear(64, MODES * 4)
        self.register_buffer("station", torch.arange(1, N + 1).float()[None, :, None])
        self.register_buffer("cols", (torch.arange(WIDTH) + 0.5) / WIDTH)
        self.register_buffer("rows", (torch.arange(HEIGHT) + 0.5) / HEIGHT)

    def logits(self, rgb, nodes, arms):
        """No camera calibration, motion, future trace or target mask enters this model."""
        tokens = self.visual(rgb * 2 - 1).flatten(2).transpose(1, 2) + self.position
        # Mean direction from the car to each route station and inverse station index.
        direction = nodes[..., 1:3].cumsum(1) / self.station
        distance = self.station.reciprocal().expand(len(rgb), -1, -1)
        q = self.query(torch.cat((self.graph(nodes, arms), direction, distance), -1))
        context, _ = self.attention(q, tokens, tokens, need_weights=False)
        features = self.fusion(torch.cat((q, context), -1))
        mask = nodes[..., 7:8]
        scores = self.score((features * mask).sum(1) / mask.sum(1).clamp_min(1))
        params = self.locations(features).reshape(len(rgb), N, MODES, 4).transpose(1, 2)
        u, v, sx, sy = params.sigmoid().unbind(-1)

        # Separable logits give an exact spatial softmax without allocating K*H*W per
        # station during training. Each mode can vary its spread with range and scene.
        def axis(grid, center, spread):
            return -0.5 * ((grid - center[..., None]) / (0.004 + 0.16 * spread[..., None])).square()

        return scores, axis(self.cols, u, sx), axis(self.rows, v, sy)

    def forward(self, rgb, nodes, arms):
        return Prediction.from_logits(self.logits(rgb, nodes, arms), nodes)


def trajectory_nll(logits, target, valid):
    """Marginalize once per path. Different stations cannot choose different modes."""
    scores, x, y = logits
    indices = target.masked_fill(~valid[..., None], 0).long()

    def log_mass(axis, index):
        bins = index[:, None, :, None].expand(-1, MODES, -1, -1)
        return F.log_softmax(axis, -1).gather(-1, bins).squeeze(-1)

    joint = log_mass(x, indices[..., 0]) + log_mass(y, indices[..., 1])
    joint = joint.masked_fill(~valid[:, None], 0).sum(-1)
    nll = -torch.logsumexp(F.log_softmax(scores, -1) + joint, dim=1)
    return nll.masked_fill(~valid.any(1), 0).sum() / valid.sum().clamp_min(1)
