"""Ribbon 0.12 forward pipeline. Supply one planned route per continuous stream."""

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
import torch

from nn.shared.road_graph import graph, sample
from camera_view import ForwardView
from pose import Camera, Estimate, Tracker, lane_centers
from pretrain import Segmenter
from ribbon012 import HEIGHT, RGB_SIZE, WIDTH, FeatureRibbon, Prediction, Ribbon012


def resize_rgb(image):
    """Raw front camera RGB, with the full field of view intact."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected uint8 RGB")
    return cv2.resize(image, RGB_SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


class PlanInputs(NamedTuple):
    nodes: np.ndarray
    arms: np.ndarray
    anchors: np.ndarray
    pixels: np.ndarray


def reproject(route, pose, camera):
    progress, path = route.local(pose)
    nodes, arms, _ = graph(route, progress, pose[2] + np.pi / 2, path)
    r, f = sample(path).T
    uv, inside = camera.project(np.column_stack((f, r, np.zeros_like(f))))
    available = inside & (nodes[:, 7] > 0)
    norm = np.minimum((uv + 0.5) / [camera.width, camera.height], 1.0)
    anchors = np.where(available[:, None], norm, -1.0).astype(np.float32)
    return PlanInputs(nodes, arms, anchors, np.where(available[:, None], uv, np.nan))


def update(tracker, observation, camera, lanes):
    state = tracker.step(observation, lanes)
    return state, reproject(tracker.route, state.corrected, camera)


@dataclass
class Frame:
    pose: Estimate
    plan: PlanInputs
    prediction: Prediction
    camera: Camera | ForwardView

    def source_lines(self):
        """Projected map and best whole path, both in original camera pixels."""
        pred = self.prediction
        best = pred.probabilities[0].argmax()
        grid = pred.paths[0, best].cpu().numpy()
        scale = np.array([self.camera.width / WIDTH, self.camera.height / HEIGHT])
        path = (grid + 0.5) * scale - 0.5
        path[~pred.planned[0].cpu().numpy()] = np.nan
        if isinstance(self.camera, ForwardView):
            return self.camera.to_source(self.plan.pixels), self.camera.to_source(path)
        return self.plan.pixels, path


class DinoPipeline:
    """Base 50 inference with the GPS/IMU projection and frozen DINOv2-S/14."""

    def __init__(self, route, backbone, model, device="cpu"):
        self.device = device
        self.backbone = backbone.eval().requires_grad_(False).to(device)
        self.model = model.eval().to(device)
        self.tracker = Tracker(route)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @classmethod
    def load(cls, path, route, backbone_path, device="cpu"):
        from dinov2.hub.backbones import dinov2_vits14

        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("kind") != "dino":
            raise ValueError("Expected a Ribbon 0.12 DINOv2 feature checkpoint")
        model = FeatureRibbon()
        model.load_state_dict(state["model"])
        backbone = dinov2_vits14(pretrained=False)
        backbone.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True))
        return cls(route, backbone, model, device)

    @torch.inference_mode()
    def step(self, image, observation, camera):
        if image.dtype != np.uint8 or image.shape != (camera.height, camera.width, 3):
            raise ValueError("Expected uint8 RGB matching the calibrated camera")
        if isinstance(camera, ForwardView):
            image = camera.warp(image)
        state = self.tracker.step(observation, ())
        plan = reproject(self.tracker.route, state.navigation, camera)
        rgb = cv2.resize(image, (336, 196), interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(rgb).unsqueeze(0).permute(0, 3, 1, 2).to(self.device).float() / 255
        tokens = self.backbone.forward_features((rgb - self.mean) / self.std)["x_norm_patchtokens"]
        # Match the Base 50 float16 patch cache and pooled input to FeatureRibbon.
        grid = tokens.half().float().transpose(1, 2).reshape(1, 384, 14, 24)
        visual = torch.nn.functional.avg_pool2d(grid, 2).half().float()
        features = (torch.from_numpy(t[None]).to(self.device) for t in plan[:3])
        return Frame(state, plan, self.model(visual, *features), camera)


class RibbonPipeline:
    """Original RGB checkpoint interface with its historical lane-based pose fit."""

    def __init__(self, route, segmenter, model, device="cpu"):
        self.device = device
        self.segmenter = segmenter.eval().to(device)
        self.model = model.eval().to(device)
        self.tracker = Tracker(route)

    @classmethod
    def load(cls, path, route, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] not in ("Ribbon 0.12", "Ribbon 0.11", "Ribbon 0.2"):
            raise ValueError("Expected a Ribbon 0.12 checkpoint")
        segmenter = Segmenter()
        segmenter.load_state_dict(checkpoint["detector"])
        model = Ribbon012(blank_rgb=checkpoint["blank_rgb"])
        model.load_state_dict(checkpoint["model"])
        return cls(route, segmenter, model, device)

    @torch.inference_mode()
    def step(self, image, observation, camera):
        if image.shape[:2] != (camera.height, camera.width):
            raise ValueError("Calibration and image dimensions disagree")
        if isinstance(camera, ForwardView):
            image = camera.warp(image)
        rgb = torch.from_numpy(resize_rgb(image)[None]).to(self.device).float() / 255
        probability = self.segmenter(rgb).softmax(1)[0].cpu().numpy()
        lanes = lane_centers(probability, camera)
        state, plan = update(self.tracker, observation, camera, lanes)
        features = (torch.from_numpy(t[None]).to(self.device) for t in plan[:3])
        return Frame(state, plan, self.model(rgb, *features), camera)
