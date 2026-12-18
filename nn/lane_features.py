"""Offline UFLDv2 lane instances and Diffusion Planner route features for LaneFuse."""

import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from .ribbon_vision import STRIDE

PLANNER_SHA = "7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45"
LANE_SHA = "376aaeaf419379c9cfefd023398609eb2e0ec4d5cbf287c94b19c304db335eab"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected checkpoint at {path}. See nn/README.md for the release.")


def lane_session(path):
    verify(path, LANE_SHA)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def decode_lines(loc_row, loc_col, exist_row, exist_col):
    """TuSimple anchors. Each row stores normalized (u, v, confidence) or zero."""
    lines = np.zeros((4, 56, 3), np.float32)
    for lane in range(4):
        inner = lane in (1, 2)
        loc, exist = (loc_row, exist_row) if inner else (loc_col, exist_col)
        yes = exist[0, 1, :, lane] - exist[0, 0, :, lane]
        selected = np.flatnonzero(yes > 0)
        if len(selected) <= len(yes) / (2 if inner else 4):
            continue
        scores = loc[0, :, selected, lane]
        peak = scores.argmax(axis=1)
        bins = np.arange(scores.shape[1])
        # The reference decoder averages only the winning bin and its neighbours.
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights *= abs(bins - peak[:, None]) <= 1
        pos = (weights @ bins / weights.sum(axis=1) + 0.5) / (len(bins) - 1)
        if inner:
            u, v = pos, np.linspace(160, 710, 56)[selected] / 720
        else:
            u, v = selected / 40, pos
        lines[lane, selected] = np.stack([u, v, 1 / (1 + np.exp(-yes[selected]))], axis=1)
    return lines


def detect(session, frame):
    rgb = cv2.resize(frame, (800, 400), interpolation=cv2.INTER_AREA)[-320:, :, ::-1]
    x = rgb.astype(np.float32) / 255
    x -= (0.485, 0.456, 0.406)
    x /= (0.229, 0.224, 0.225)
    names = ["loc_row", "loc_col", "exist_row", "exist_col"]
    return decode_lines(*session.run(names, {"images": x.transpose(2, 0, 1)[None]}))


def lane_cache(drive, session, directory):
    """Cache RGB and four independent boundary curves at the same stride as YOLOP."""
    video = drive / "video.mp4"
    key = f"{video.stat().st_mtime_ns}-{video.stat().st_size}-{STRIDE}-{LANE_SHA[:12]}"
    target = directory / f"lanes-v1-{key}.npz"
    if not target.exists():
        reader = cv2.VideoCapture(str(video))
        lines, colors = [], []
        try:
            count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
            if count <= 0:
                raise ValueError(f"Cannot open {video}")
            for i in range(count):
                if not reader.grab():
                    raise ValueError(f"Missing frame {i}")
                if i % STRIDE:
                    continue
                ok, frame = reader.retrieve()
                if not ok:
                    raise ValueError(f"Unreadable frame {i}")
                lines.append(detect(session, frame))
                colors.append(
                    cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                )
                if len(lines) % 200 == 0:
                    print(f"Encoded {len(lines)} of {(count + STRIDE - 1) // STRIDE}", flush=True)
        finally:
            reader.release()
        directory.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            archive = Path(tmp) / "lanes.npz"
            np.savez_compressed(archive, lines=lines, colors=colors)
            archive.replace(target)
    with np.load(target) as cache:
        return cache["lines"], cache["colors"]


def route_input(path):
    """Use the plan as one centerline proxy. Unavailable lane slots stay zero."""
    s, right, forward = path
    points = np.linspace(0.0, s[-1], 20)
    xy = np.stack([np.interp(points, s, forward), -np.interp(points, s, right)], axis=1)
    tokens = np.zeros((25, 20, 4), np.float32)
    tokens[0, :, :2] = xy
    tokens[0, :-1, 2:] = np.diff(xy, axis=0)
    # Published route_lanes normalizer for [forward, left, d_forward, d_left].
    tokens[0, :, 0] -= 10
    tokens[0] /= 20
    return tokens


def mlp(inputs, hidden):
    # Match the published weight names, omitting dropout for frozen inference.
    layers = nn.Sequential()
    layers.add_module("fc1", nn.Linear(inputs, hidden))
    layers.add_module("act", nn.GELU())
    layers.add_module("fc2", nn.Linear(hidden, hidden))
    return layers


class RouteEncoder(nn.Module):
    """Inference-only adapter for the Diffusion Planner route MLP-Mixer."""

    def __init__(self):
        super().__init__()
        self.channel_pre_project = mlp(4, 64)
        self.token_pre_project = mlp(500, 32)
        self.Mixer = nn.Module()
        self.Mixer.norm1 = nn.LayerNorm(64)
        self.Mixer.tokens_mlp = mlp(32, 32)
        self.Mixer.norm2 = nn.LayerNorm(64)
        self.Mixer.channels_mlp = mlp(64, 64)
        self.norm = nn.LayerNorm(64)
        self.emb_project = mlp(64, 192)

    @classmethod
    def load(cls, path):
        verify(path, PLANNER_SHA)
        weights = torch.load(path, weights_only=True, map_location="cpu")["ema_state_dict"]
        prefix = "module.decoder.decoder.dit.route_encoder."
        model = cls()
        model.load_state_dict(
            {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
        )
        return model.eval().requires_grad_(False)

    def forward(self, tokens):
        x = self.channel_pre_project(tokens.flatten(1, 2))
        x = self.token_pre_project(x.transpose(1, 2)).transpose(1, 2)
        block = self.Mixer
        x = x + block.tokens_mlp(block.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + block.channels_mlp(block.norm2(x))
        encoded = self.emb_project(self.norm(x.mean(dim=1)))
        return encoded * tokens.flatten(1).ne(0).any(dim=1, keepdim=True)
