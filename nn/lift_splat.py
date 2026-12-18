"""Offline single-camera adapter for the published LSS vehicle checkpoint.

See https://github.com/nv-tlabs/lift-splat-shoot for weights and architecture.
The BEV head uses (forward, left) indices. Measurements use (right, forward)
metres from the ground point below the lens, as in nn.validate_ipm.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ipm import lens_parameters
from .ipm_calibration import direction, rays


@dataclass(frozen=True)
class Crop:
    """Undo the evaluation resize and crop when casting rays."""

    scale: float
    width: int
    height: int
    left: int
    top: int

    @classmethod
    def for_shape(cls, shape):
        h, w = shape[:2]
        scale = max(352 / w, 128 / h)
        width, height = int(w * scale), int(h * scale)
        return cls(scale, width, height, (width - 352) // 2, int(0.89 * height) - 128)

    def tensor(self, frame):
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        resized = rgb.resize((self.width, self.height))
        image = resized.crop((self.left, self.top, self.left + 352, self.top + 128))
        data = torch.from_numpy(np.array(image)).float() / 255
        data = (data - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        return data.permute(2, 0, 1).unsqueeze(0)

    def original(self, pixels):
        return (pixels + [self.left, self.top]) / self.scale

    def normalized(self, pixels):
        return 2 * (pixels * self.scale - [self.left, self.top]) / [351, 127] - 1


def road_rays(pixels, camera, shape, lens):
    """Right, forward, down per metre of optical-axis depth."""
    forward, down = direction(
        *np.radians([camera.pitch_up_deg, camera.roll_deg, camera.yaw_left_deg])
    )
    axes = np.stack([np.cross(down, forward), forward, down])
    return rays(pixels, lens_parameters(camera, shape, lens)) @ axes.T


def probe(pixels, camera, shape, lens, probability, depths):
    """Expected ground coordinates and depth SD of the lift at original pixels.

    This probes a depth distribution before pooling. It does not decode
    objects. Preserve all depth bins, even those beyond the comparison crop.
    """
    grid = Crop.for_shape(shape).normalized(pixels)
    samples = F.grid_sample(
        probability[None],
        torch.as_tensor(grid, dtype=probability.dtype)[None, None],
        align_corners=True,
        padding_mode="border",
    )[0, :, 0].T
    mean = samples @ depths
    sd = ((samples @ depths.square() - mean.square()).clamp_min(0)).sqrt()
    xy = road_rays(pixels, camera, shape, lens)[:, :2] * mean.numpy()[:, None]
    valid = (abs(grid) <= 1).all(axis=1)
    return np.where(valid[:, None], xy, np.nan), np.where(valid, sd.numpy(), np.nan)


def scatter(points, features):
    """Sum feature votes into the checkpoint's 0.5 m grid and single height slab."""
    forward, left, height = points.T
    # Match the reference model's truncation toward zero *before* clipping.
    # In particular it folds votes just below the height slab into voxel 0.
    i = ((forward + 50) * 2).astype(np.int64)
    j = ((left + 50) * 2).astype(np.int64)
    k = ((height + 10) / 20).astype(np.int64)
    keep = (i >= 0) & (i < 200) & (j >= 0) & (j < 200) & (k == 0)
    index = torch.from_numpy((200 * i + j)[keep])
    bev = features.new_zeros((40000, features.shape[1]))
    bev.index_add_(0, index, features[torch.from_numpy(keep)])
    return bev.T.reshape(1, -1, 200, 200)


def splat(frame_shape, camera, lens, pixels, depths, probability, features):
    """Lift all feature vectors along their rays and pool without a plane prior."""
    axes = road_rays(pixels, camera, frame_shape, lens)
    points = axes[:, [1, 0, 2]] * [1, -1, -1]  # forward, left, up
    xyz = points[None] * depths.numpy()[:, None, None]
    xyz[:, :, 2] += camera.height_m
    votes = probability.flatten(1)[:, :, None] * features.flatten(1).T[None]
    return scatter(xyz.reshape(-1, 3), votes.flatten(0, 1))


def ipm_features(frame_shape, camera, lens, features):
    """Sample the identical encoder map on the vehicle decoder's ground plane."""
    rows, cols = np.indices((200, 200))
    forward, right = (rows.ravel() - 99.5) / 2, (99.5 - cols.ravel()) / 2
    uv, depth, _ = camera.project(frame_shape, right, forward)
    base = lens_parameters(camera, frame_shape)
    k = lens_parameters(camera, frame_shape, lens)
    uv = (uv - base[2:]) / base[:2] * k[:2] + k[2:]
    grid = Crop.for_shape(frame_shape).normalized(uv)
    grid[(depth <= 0.1) | (abs(grid) > 1).any(axis=1)] = 2
    lookup = torch.as_tensor(grid, dtype=features.dtype).view(1, 200, 200, 2)
    return F.grid_sample(features[None], lookup, align_corners=True)


def forward_view(bev):
    """Extract the 20 × 25 m view, top far and right positive."""
    return bev[..., 100:150, 80:120].flip((-2, -1))


def _conv(in_channels, out_channels):
    return [
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    ]


class _Fusion(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.conv = nn.Sequential(*_conv(channels, width), *_conv(width, width))

    def forward(self, skip, deep):
        high = F.interpolate(deep, skip.shape[-2:], mode="bilinear", align_corners=True)
        return self.conv(torch.cat([skip, high], dim=1))


class VehicleLSS:
    """Frozen CPU inference for one camera using the original vehicle weights."""

    def __init__(self, checkpoint):
        from efficientnet_pytorch import EfficientNet
        from torchvision.models import resnet18

        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        frustum = weights["frustum"]
        self.depths = frustum[:, 0, 0, 2].contiguous()
        self.locations = frustum[0, :, :, :2].flatten(0, 1).numpy()
        if (
            frustum.shape != (41, 8, 22, 3)
            or not torch.equal(self.depths, torch.arange(4, 45))
            or weights["nx"].tolist() != [200, 200, 1]
            or weights["dx"].tolist() != [0.5, 0.5, 20]
            or weights["bx"].tolist() != [-49.75, -49.75, 0]
        ):
            raise ValueError("Expected the original LSS vehicle checkpoint geometry")

        self.encoder = nn.Module()
        self.encoder.trunk = EfficientNet.from_name("efficientnet-b0")
        self.encoder.up1 = _Fusion(432, 512)
        self.encoder.depthnet = nn.Conv2d(512, 105, 1)
        self.decoder = nn.Module()
        backbone = resnet18(weights=None)
        self.decoder.conv1 = nn.Conv2d(64, 64, 7, stride=2, padding=3, bias=False)
        for part in ("bn1", "layer1", "layer2", "layer3"):
            setattr(self.decoder, part, getattr(backbone, part))
        self.decoder.up1 = _Fusion(320, 256)
        self.decoder.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            *_conv(256, 128),
            nn.Conv2d(128, 1, 1),
        )
        for module, prefix in [(self.encoder, "camencode."), (self.decoder, "bevencode.")]:
            module.load_state_dict(
                {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}
            )
            module.eval()

    @torch.inference_mode()
    def encode(self, frame):
        trunk = self.encoder.trunk
        image = Crop.for_shape(frame.shape).tensor(frame)
        x = trunk._swish(trunk._bn0(trunk._conv_stem(image)))
        for i, block in enumerate(trunk._blocks):
            x = block(x)
            if i == 10:  # Last 112-channel B0 block before the final downsampling.
                skip = x
        fused = self.encoder.up1(skip, x)
        logits, features = self.encoder.depthnet(fused)[0].split([41, 64])
        return logits.softmax(0), features

    @torch.inference_mode()
    def decode(self, bev):
        head = self.decoder
        skip = head.layer1(F.relu(head.bn1(head.conv1(bev))))
        deep = head.layer3(head.layer2(skip))
        return forward_view(head.up2(head.up1(skip, deep)))[0, 0].sigmoid()

    def lift(self, shape, camera, lens, probability, features):
        pixels = Crop.for_shape(shape).original(self.locations)
        return splat(shape, camera, lens, pixels, self.depths, probability, features)
