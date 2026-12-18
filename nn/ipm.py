"""Single-camera inverse perspective mapping and an independent BEV feature encoder."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from replay_navigation import Camera


def lens_parameters(camera, image_shape, intrinsics_px=None):
    """Focal lengths and principal point in the decoded landscape image."""
    h, w = image_shape[:2]
    if intrinsics_px is None:
        f = w / (2 * np.tan(np.radians(camera.horizontal_fov_deg) / 2))
        return np.array([f, f, w / 2, h / 2])
    k = np.asarray(intrinsics_px, dtype=float)
    if not (
        k.shape == (4,)
        and np.isfinite(k).all()
        and (k[:2] > 0).all()
        and 0 <= k[2] < w
        and 0 <= k[3] < h
    ):
        raise ValueError("Invalid intrinsics for the decoded image")
    return k


@dataclass(frozen=True)
class GroundGrid:
    """Metres from the point below the lens. Image up is forward, right is right."""

    width_m: int = 20
    forward_m: int = 25
    pixels_per_m: int = 20

    def __post_init__(self):
        if min(self.width_m, self.forward_m, self.pixels_per_m) <= 0:
            raise ValueError("Ground dimensions and resolution must be positive")

    def pixels(self, right, forward):
        """Map vehicle-relative metres to BEV pixel centres, without clipping."""
        x = self.width_m / 2 + np.asarray(right)
        y = self.forward_m - np.asarray(forward)
        return np.stack((x, y), axis=-1) * self.pixels_per_m - 0.5

    def sampling_grid(self, camera: Camera, image_shape, intrinsics_px=None):
        """Return an H x W x 2 lookup for grid_sample. Reuse for a fixed camera.

        Project ground cell centres into the full-resolution source image, so the
        inverse warp has no holes. Lens metadata must be in decoded pixel axes.
        """
        h, w = image_shape[:2]
        ppm = self.pixels_per_m
        right = (np.arange(self.width_m * ppm) + 0.5) / ppm - self.width_m / 2
        forward = self.forward_m - (np.arange(self.forward_m * ppm) + 0.5) / ppm
        x, z = np.meshgrid(right, forward)
        uv, depth, _ = camera.project(image_shape, x.ravel(), z.ravel())
        if intrinsics_px is not None:
            fx, fy, cx, cy = lens_parameters(camera, image_shape, intrinsics_px)
            # Keep the renderer's exact mount rotation and replace its pinhole lens.
            focal = lens_parameters(camera, image_shape)[0]
            uv = (uv - [w / 2, h / 2]) / focal * [fx, fy] + [cx, cy]

        valid = (depth > 0.1) & (uv >= 0).all(1) & (uv <= [w - 1, h - 1]).all(1)
        grid = 2 * (uv + 0.5) / [w, h] - 1  # pixel centres, align_corners=False
        grid[~valid] = 2
        return torch.from_numpy(grid.reshape(*x.shape, 2).astype(np.float32))


class IPMEncoder(nn.Module):
    """Experimental RGB + camera coverage encoder, separate from RibbonNet.visual."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 8, 5, stride=3, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((5, 4)),
            nn.Flatten(),
            nn.Linear(16 * 5 * 4, 24),
            nn.SiLU(),
        )

    @staticmethod
    def project(rgb, grid):
        """Warp B x 3 x H x W RGB floats in [0,1] with a shared or per-frame grid.

        The fourth channel reports in-frame coverage, including any occluders.
        This stage has no weights and can be used before training.
        """
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("Expected a floating point RGB batch in NCHW order")
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
        if grid.ndim != 4 or grid.shape[-1] != 2 or grid.shape[0] not in (1, len(rgb)):
            raise ValueError("Expected one sampling grid or one per frame")
        grid = grid.to(rgb).expand(len(rgb), -1, -1, -1)
        valid = (grid.abs() <= 1).all(dim=-1).unsqueeze(1)
        pixels = F.grid_sample(rgb, grid, mode="bilinear", align_corners=False)
        return torch.cat((pixels * valid, valid.to(rgb.dtype)), dim=1)

    def forward(self, rgb, grid):
        """Return a 24-value embedding per frame. The CNN needs its own training."""
        return self.features(self.project(rgb, grid))
