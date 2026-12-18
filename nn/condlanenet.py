"""Frozen CondLaneNet-L (CULane) inference without CUDA or MMDetection.

Architecture and decoding follow aliyun/conditional-lane-detection at c57b242,
configs/condlanenet/culane/culane_large_test.py. Coordinates are in source pixels.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CULANE_SHA = "5b33d314be3b6b05e27eca9ea345dbb659cf6acba00607a0cbad432935b4bf9d"
SIZE = (800, 320)
STRIDE = 4
MEAN = np.array([75.3, 76.6, 77.6], np.float32)
STD = np.array([50.5, 53.8, 54.3], np.float32)


def prepare(frame):
    """Scale the CULane crop to the height of the source image. Keep BGR order."""
    top = round(frame.shape[0] * 270 / 590)
    crop = cv2.resize(frame[top:], SIZE, interpolation=cv2.INTER_LINEAR)
    return (crop.astype(np.float32) - MEAN) / STD, top


def conv(inputs, outputs=64, kernel=3, normalize=True):
    block = nn.Sequential()
    block.add_module(
        "conv", nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=not normalize)
    )
    if normalize:
        block.add_module("bn", nn.BatchNorm2d(outputs))
        block.add_module("relu", nn.ReLU())
    return block


def position_encoding():
    # The attention layers use 1-based, unnormalized positions.
    rows, cols = torch.meshgrid(torch.arange(1, 11), torch.arange(1, 26), indexing="ij")
    periods = 10000 ** (torch.arange(64, dtype=torch.float32) / 64)
    axes = []
    for coord in (rows, cols):
        phase = coord[..., None] / periods
        axes.append(torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2))
    return torch.cat(axes, -1).permute(2, 0, 1).unsqueeze(0)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pre_conv = conv(channels, 256)
        self.query_conv = nn.Conv2d(256, 64, 1)
        self.key_conv = nn.Conv2d(256, 64, 1)
        self.value_conv = nn.Conv2d(256, 256, 1)
        self.final_conv = conv(256, 256)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.register_buffer("pos", position_encoding(), persistent=False)

    def forward(self, x):
        x = self.pre_conv(x) + self.pos
        q = self.query_conv(x).flatten(2).transpose(1, 2)
        k = self.key_conv(x).flatten(2)
        v = self.value_conv(x).flatten(2)
        weights = (q @ k).softmax(-1)
        mixed = (v @ weights.transpose(1, 2)).reshape_as(x)
        return self.final_conv(x + self.gamma * mixed)


def seeds(heat):
    """Group nearby heatmap peaks in scan order like the released CULane decoder."""
    maxima = F.max_pool2d(heat[None], 3, stride=1, padding=1)[0]
    groups = []
    for y, x in torch.nonzero((heat > 0.5) & (heat == maxima)).tolist():
        for group in groups:
            if any((gy - y) ** 2 + (gx - x) ** 2 <= 16 for gy, gx in group):
                group.append((y, x))
                break
        else:
            groups.append([(y, x)])
    # Upstream choose_highest_score never updates highest_score and retains the last.
    return [group[-1] for group in groups]


def decode(heat, params, features, mlp, shape, top):
    """Apply each peak's two conditional 1x1 filters and decode the valid row span."""
    peaks = seeds(heat)
    if not peaks:
        return []
    iy, ix = zip(*peaks)
    filters = params[:, list(iy), list(ix)].T.reshape(-1, 2, 67)
    h, w = features.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    # The reference implementation divides BOTH coordinate channels by the width.
    inputs = torch.cat((torch.stack((xs, ys)) / w, features)).flatten(1)
    maps = filters[:, :, :66] @ inputs + (filters[:, :, 66:] - 2.19)
    masks, offsets = maps.view(-1, 2, h, w).unbind(1)
    active = mlp(masks.transpose(1, 2)).argmax(1)
    columns = (masks.softmax(-1) * torch.arange(w)).sum(-1).long().clamp(0, w - 1)
    x = columns + offsets.gather(2, columns.unsqueeze(-1)).squeeze(-1)
    lines = []
    for i, (row, col) in enumerate(peaks):
        valid = active[i].nonzero().flatten()
        if not len(valid):
            continue
        # One additional row on either side, as in CondLanePostProcessor.
        indices = torch.arange(max(0, int(valid[0]) - 1), min(h, int(valid[-1]) + 2))
        u = x[i, indices] * (STRIDE * shape[1] / SIZE[0])
        v = top + indices * (STRIDE * (shape[0] - top) / SIZE[1])
        lines.append((float(heat[row, col]), torch.stack((u, v), 1).numpy()))
    return lines


class CondLaneNet(nn.Module):
    """ResNet-101, two attention layers and feature maps at strides 4 and 16."""

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet101

        self.backbone = resnet101(weights=None)
        del self.backbone.fc
        self.neck = nn.Module()
        self.neck.trans_head = nn.Module()
        self.neck.trans_head.attn_layers = nn.Sequential(Attention(2048), Attention(256))
        self.neck.lateral_convs = nn.ModuleList(
            conv(c, kernel=1, normalize=False) for c in (256, 512, 1024, 256)
        )
        self.neck.fpn_convs = nn.ModuleList(conv(64, normalize=False) for _ in range(4))
        head = self.bbox_head = nn.Module()
        head.mask_branch = nn.Sequential(conv(64), conv(64), conv(64))
        head.ctnet_head = nn.Module()
        for key, channels in (("hm", 1), ("params", 134)):
            head.ctnet_head.add_module(
                key,
                nn.Sequential(
                    nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, channels, 1)
                ),
            )
        head.mlp = nn.Module()
        head.mlp.layers = nn.ModuleList([nn.Conv1d(200, 64, 1), nn.Conv1d(64, 2, 1)])

    @classmethod
    def load(cls, path, device="cpu"):
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CULANE_SHA:
                raise ValueError("Expected the official CondLaneNet culane_large.pth")
        state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
        # The published forward path shares the mask features with the offset head.
        model = cls()
        model.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("bbox_head.reg_branch.")}
        )
        model.eval().requires_grad_(False).to(device)
        model.bbox_head.mlp.cpu()
        return model

    def forward(self, x):
        b, neck, head = self.backbone, self.neck, self.bbox_head
        s4 = b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x)))))
        s8 = b.layer2(s4)
        s16 = b.layer3(s8)
        s32 = neck.trans_head.attn_layers(b.layer4(s16))
        pyramid = [layer(f) for layer, f in zip(neck.lateral_convs, (s4, s8, s16, s32))]
        for i in (2, 1, 0):
            pyramid[i] += F.interpolate(pyramid[i + 1], scale_factor=2, mode="nearest")
        peaks = neck.fpn_convs[2](pyramid[2])
        heat = head.ctnet_head.hm(peaks).sigmoid().clamp(1e-4, 1 - 1e-4)
        params = head.ctnet_head.params(peaks)
        features = head.mask_branch(neck.fpn_convs[0](pyramid[0]))
        return heat[:, 0], params, features

    @torch.inference_mode()
    def predict(self, frames):
        """Batched feature extraction, then per-image CPU decoding."""
        images, tops = zip(*(prepare(frame) for frame in frames))
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        heat, params, features = (a.cpu() for a in self(x.to(self.backbone.conv1.weight.device)))
        hidden, out = self.bbox_head.mlp.layers

        def mlp(values):
            return out(F.relu(hidden(values)))

        return [
            decode(h, p, f, mlp, frame.shape, top)
            for h, p, f, frame, top in zip(heat, params, features, frames, tops)
        ]
