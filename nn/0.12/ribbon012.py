"""Cross-attention over image features and projected navigation for Ribbon 0.12."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from nn.shared.road_graph import N, RoadGraph

RGB_SIZE = (192, 108)  # width, height
WIDTH, HEIGHT = 320, 180
MODES = 3
OFFSET_UNIT = 0.10  # normalized image units per raw output, shared by both decoders


def planned_stations(nodes, map_uv):
    """The projection is unavailable for padded, behind-camera or offscreen stations."""
    return nodes[..., 7].bool() & ((map_uv >= 0) & (map_uv <= 1)).all(-1)


class Prediction(NamedTuple):
    probabilities: torch.Tensor  # B, K (one choice for the entire path)
    paths: torch.Tensor  # B, K, N, 2 in camera grid pixels (column, row)
    x: torch.Tensor  # B, K, N, W
    y: torch.Tensor  # B, K, N, H
    planned: torch.Tensor  # B, N, independent of any target masks

    @classmethod
    def from_logits(cls, logits, nodes, map_uv):
        scores, x, y = logits
        paths = torch.stack((x.argmax(-1), y.argmax(-1)), -1)
        return cls(
            scores.softmax(-1), paths, x.softmax(-1), y.softmax(-1), planned_stations(nodes, map_uv)
        )

    def pixels(self):
        """B x N x H x W. Each planned station sums to one, padding to zero."""
        weights = self.probabilities[:, :, None, None]
        rows = (weights * self.y).transpose(1, 2).transpose(2, 3)
        return (rows @ self.x.transpose(1, 2)) * self.planned[..., None, None]


def visual_encoder():
    return nn.Sequential(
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


class Ribbon012(nn.Module):
    """Route queries attend to spatial RGB features in the original camera view."""

    def __init__(self, *, blank_rgb=False):
        super().__init__()
        self.blank_rgb = blank_rgb
        self.visual = visual_encoder()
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

        self.map_position = nn.Linear(2, 48, bias=False)
        # Token centers in normalized camera coordinates. Give three heads
        # progressively wider neighborhoods and leave the fourth global.
        y, x = torch.meshgrid(torch.arange(7), torch.arange(12), indexing="ij")
        self.register_buffer("token_xy", torch.stack((x, y), -1).flatten(0, 1) + 0.5)
        self.register_buffer("resolution", torch.tensor([12.0, 7.0]))
        self.register_buffer("precision", torch.tensor([1.0, 0.5, 0.25, 0.0])[None, :, None, None])
        # Start at the projected map. Keep independent spreads and mode scores.
        with torch.no_grad():
            self.locations.weight.view(MODES, 4, -1)[:, :2].zero_()
            self.locations.bias.view(MODES, 4)[:, :2].zero_()

    def attention_bias(self, uv):
        delta = uv[:, :, None] * self.resolution - self.token_xy
        distance2 = delta.square().sum(-1)
        return (-0.5 * distance2[:, None] * self.precision).flatten(0, 1)

    def visual_tokens(self, rgb):
        image = torch.zeros_like(rgb) if self.blank_rgb else rgb * 2 - 1
        return self.visual(image).flatten(2).transpose(1, 2)

    def offsets(self, raw):
        """Historical RGB heads use bounded corrections."""
        return OFFSET_UNIT * raw.tanh()

    def logits(self, rgb, nodes, arms, map_uv):
        """map_uv contains only the current projected plan, never the driven trace."""
        tokens = self.visual_tokens(rgb) + self.position
        # Mean direction from the car to each route station and inverse station index.
        direction = nodes[..., 1:3].cumsum(1) / self.station
        distance = self.station.reciprocal().expand(len(rgb), -1, -1)
        q = self.query(torch.cat((self.graph(nodes, arms), direction, distance), -1))
        planned = planned_stations(nodes, map_uv)
        uv = map_uv.masked_fill(~planned[..., None], 0.5)
        q = q + self.map_position(uv - 0.5)
        bias = self.attention_bias(uv)
        context, _ = self.attention(q, tokens, tokens, attn_mask=bias, need_weights=False)
        features = self.fusion(torch.cat((q, context), -1))
        mask = planned[..., None].to(features.dtype)
        scores = self.score((features * mask).sum(1) / mask.sum(1).clamp_min(1))
        params = self.locations(features).reshape(len(rgb), N, MODES, 4).transpose(1, 2)
        centers = uv[:, None] + self.offsets(params[..., :2])
        u, v = centers.unbind(-1)
        sx, sy = params[..., 2:].sigmoid().unbind(-1)

        # Separable logits give an exact spatial softmax without allocating K*H*W per
        # station during training. Each mode can vary its spread with range and scene.
        def axis(grid, center, spread):
            return -0.5 * ((grid - center[..., None]) / (0.004 + 0.16 * spread[..., None])).square()

        return scores, axis(self.cols, u, sx), axis(self.rows, v, sy)

    def forward(self, rgb, nodes, arms, map_uv):
        return Prediction.from_logits(self.logits(rgb, nodes, arms, map_uv), nodes, map_uv)


class FeatureRibbon(Ribbon012):
    """Ribbon 0.12 head for a 7 by 12 grid of 384-channel frozen features."""

    def __init__(self, *, linear_offsets=True):
        super().__init__()
        self.register_buffer("linear_offsets", torch.tensor(linear_offsets, dtype=torch.bool))
        # Preserve the same seed state for batch shuffling as in the original 0.12 run.
        with torch.random.fork_rng(devices=[]):
            self.visual = nn.Sequential(nn.Conv2d(384, 48, 1), nn.GroupNorm(4, 48), nn.SiLU())

    def visual_tokens(self, features):
        return self.visual(features).flatten(2).transpose(1, 2)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Feature checkpoints saved before the linear decoder all used tanh.
        state_dict.setdefault(prefix + "linear_offsets", torch.tensor(False))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def offsets(self, raw):
        # Keep the original slope at zero so only saturation changes. For
        # example, a raw output of 3 moves the center by 30% of that axis.
        return OFFSET_UNIT * torch.where(self.linear_offsets, raw, raw.tanh())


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
