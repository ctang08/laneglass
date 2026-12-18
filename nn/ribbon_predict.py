"""Inference tools shared by the offline comparison and opt-in USB preview."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from drive_paths import PREDICTIONS

from .ribbon_net import RibbonNet, apply_delta
from .ribbon_vision import detector, extract

DEFAULT_MODEL = PREDICTIONS / "ribbon_net" / "model.pt"


def load_model(path=DEFAULT_MODEL):
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Unknown ribbon checkpoint version")
    model = RibbonNet()
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def predict(model, path, inputs, vision):
    nodes, arms, motion = inputs
    x = [
        torch.as_tensor(a, dtype=torch.float32).unsqueeze(0) for a in (nodes, arms, vision, motion)
    ]
    x[2] = x[2] / 255
    delta = model(*x)[0].numpy()
    return apply_delta(path, delta)


def gray(frame):
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class Occlusion:
    """Warp the last detection boxes to this frame using backward optical flow."""

    def __init__(self):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.grid = np.stack(np.meshgrid(np.arange(320), np.arange(180)), axis=-1).astype(
            np.float32
        )

    def visible(self, frame, reference, boxes):
        if not boxes.any():
            return None
        optical = self.flow.calc(gray(frame), reference, None)
        mask = cv2.remap(boxes, self.grid + optical, None, cv2.INTER_NEAREST)
        return 255 - cv2.dilate(mask, np.ones((3, 3), np.uint8))


class LivePredictor:
    """Run the heavy detector off the USB and rendering threads, one job at a time."""

    def __init__(self, path=DEFAULT_MODEL, auto_tilt=True):
        self.auto_tilt = auto_tilt
        self.model = load_model(path)
        self.detector = detector()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.occlusion = Occlusion()
        self.pending = self.latest = None

    def close(self):
        self.pool.shutdown()

    def analyze(self, frame, stamp, revision):
        vision, boxes = extract(self.detector, frame)
        return stamp, revision, vision, gray(frame), boxes

    def update(self, image, snap):
        if self.pending is not None and self.pending.done():
            self.latest = self.pending.result()
            self.pending = None
        now = snap.frame.uptime_ns
        if self.pending is None:
            self.pending = self.pool.submit(self.analyze, image.copy(), now, snap.revision)
        if self.latest is None:
            return None
        stamp, revision, vision, reference, boxes = self.latest
        if revision != snap.revision or not 0 <= now - stamp <= 500_000_000:
            return None
        # During a wider road match, keep the short geometry and vehicle mask
        # without inferring a lane-level maneuver from an uncertain position.
        path = snap.ahead
        if snap.inputs is not None:
            path = predict(self.model, path, snap.inputs, vision)
        return path, self.occlusion.visible(image, reference, boxes)
