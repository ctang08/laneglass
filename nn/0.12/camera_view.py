"""Phone extrinsics and optional forward-facing camera space for Ribbon 0.12."""

import cv2
import numpy as np

from nn.shared.cameras import Camera as PhoneMount
from mount_calibration import direction
from pose import Camera
from replay_navigation import lens_parameters


def phone_camera(mount: PhoneMount, shape, lens=None, *, forward_m=0.0, right_m=0.0):
    """Convert a landscape phone mount to the forward/right/up vehicle frame."""
    if not np.isfinite([forward_m, right_m]).all():
        raise ValueError("Camera position must be finite")
    forward, down = direction(*np.radians([mount.pitch_up_deg, mount.roll_deg, mount.yaw_left_deg]))
    rotation = np.stack([forward, np.cross(down, forward), -down])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation[:, [2, 0, 1]] * [1, 1, -1]
    extrinsic[:3, 3] = [forward_m, right_m, mount.height_m]
    fx, fy, cx, cy = lens_parameters(mount, shape, lens)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return Camera(k, extrinsic, shape[1], shape[0])


class ForwardView:
    """Rotate rays into a level front camera without moving its optical center.

    Use this as the camera for lane detection and route projection. Both encoders
    must see the corresponding rectified image. Decode back into the source only
    after inference. No ground-plane or scene-depth assumption enters the warp.
    """

    def __init__(self, source, horizontal_fov_deg=70.0):
        if not 0 < horizontal_fov_deg < 180:
            raise ValueError("Expected horizontal field of view in (0, 180) degrees")
        self.width, self.height = w, h = source.width, source.height
        # Match the training camera after the network's fixed-size resize, even
        # when the phone delivers a different aspect ratio.
        fx = w / (2 * np.tan(np.radians(horizontal_fov_deg) / 2))
        fy = fx * (16 * h) / (9 * w)
        k = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
        mount = np.eye(4)
        mount[:3, 3] = source.cam2ego[:3, 3]
        self.camera = Camera(k, mount, w, h)
        # Optical (right, down, depth) -> camera (forward, right, up).
        axes = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]])
        rotation = axes.T @ source.cam2ego[:3, :3] @ axes
        self.transform = k @ rotation @ np.linalg.inv(source.intrinsic)
        self.inverse = np.linalg.inv(self.transform)

    def warp(self, rgb):
        """Keep the source resolution and fill missing rays with neutral RGB."""
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB matching the calibrated source")
        return cv2.warpPerspective(
            rgb, self.transform, (self.width, self.height), borderValue=(124, 116, 104)
        )

    def to_source(self, uv):
        """Return native camera pixels, leaving missing or unobserved rays as NaN."""
        uv = np.asarray(uv, dtype=float)
        size = [self.width, self.height]
        ray = uv @ self.inverse[:, :2].T + self.inverse[:, 2]
        depth = ray[..., 2:]
        native = ray[..., :2] / np.maximum(depth, 1e-10)
        ok = (depth > 1e-10) & (uv >= 0) & (uv < size) & (native >= 0) & (native < size)
        return np.where(ok.all(axis=-1, keepdims=True), native, np.nan)

    def project(self, xyz):
        uv, inside = self.camera.project(xyz)
        return uv, inside & np.isfinite(self.to_source(uv)).all(1)

    def ground(self, uv):
        ground = self.camera.ground(uv)
        ground[~np.isfinite(self.to_source(uv)).all(1)] = np.nan
        return ground
