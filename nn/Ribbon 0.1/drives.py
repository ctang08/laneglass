"""Read the current route masks and raw RGB. Project weak labels into the camera only."""

import csv
from contextlib import closing
from typing import NamedTuple

import cv2
import numpy as np
import torch

from nn.prepare_drive import build_samples
from nn.preview_ipm import calibrated_cameras, frame_cameras
from nn.ribbon_net import sample
from nn.ribbon_vision import cache_path
from drive_paths import PREDICTIONS, drive_id

from ribbon01 import HEIGHT, RGB_SIZE, WIDTH


class Samples(NamedTuple):
    rgb: torch.Tensor  # uint8 CHW
    nodes: torch.Tensor
    arms: torch.Tensor
    target: torch.Tensor  # integer pixel labels
    valid: torch.Tensor

    def inputs(self, indices, device):
        rgb, nodes, arms = (t[indices].to(device) for t in self[:3])
        return rgb.float() / 255, nodes, arms


def split(drives):
    """Respect the two reserved folders regardless of training history."""
    if len({drive_id(d) for d in drives}) != len(drives):
        raise ValueError("Duplicate recording ID")
    val = [d for d in drives if d.name.endswith("_validation")]
    test = [d for d in drives if d.name.endswith("_test")]
    if len(val) != 1 or len(test) != 1:
        raise ValueError("Expected exactly one _validation and one _test recording")
    return [d for d in drives if d not in val + test], val[0], test[0]


def plan_source(drive):
    if (drive / "routes.csv").exists():
        with (drive / "routes.csv").open(newline="") as stream:
            return "recorded" if any(row["route_file"] for row in csv.DictReader(stream)) else None
    if (drive / "route.json").exists():
        return "recorded"
    if (PREDICTIONS / drive_id(drive) / "planned_route.geojson").exists():
        return "retrospective"
    return None


def project(camera, shape, lens, points):
    uv, depth, _ = camera.project(shape, *points.T, lens)
    inside = (depth > 1) & np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv < shape[::-1]).all(1)
    return uv, inside


def targets(camera, shape, lens, points, eligible, vehicles):
    uv, inside = project(camera, shape, lens, points)
    bins = np.zeros_like(uv, dtype=np.int64)
    bins[inside] = np.floor(uv[inside] * [WIDTH, HEIGHT] / shape[::-1]).astype(np.int64)
    visible = inside & ~vehicles[bins[:, 1], bins[:, 0]]
    return uv, bins, eligible & visible, eligible & inside


def frames(drive, indices, count):
    """Sequential decoding avoids keyframe seeking and any intermediate RGB files."""
    with closing(Video(drive, count)) as source:
        for i in indices:
            while source.index < i:
                if not source.reader.grab():
                    raise ValueError(f"Missing frame {source.index + 1} in {drive}")
                source.index += 1
            ok, bgr = source.reader.retrieve()
            if not ok or bgr.shape[:2] != source.shape:
                raise ValueError(f"Cannot decode frame {i} in {drive}")
            yield bgr


class Video:
    def __init__(self, drive, count):
        self.reader = cv2.VideoCapture(str(drive / "video.mp4"))
        self.index = -1
        if not self.reader.isOpened() or int(self.reader.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            self.close()
            raise ValueError(f"Video and timestamps disagree in {drive}")
        self.shape = tuple(
            int(self.reader.get(p)) for p in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        self.fps = self.reader.get(cv2.CAP_PROP_FPS)

    def close(self):
        self.reader.release()


def load(drive, *, replay=False, baseline=False):
    source = plan_source(drive)
    report = dict(drive=drive_id(drive), plan=source)
    if source is None:
        return None, {}, report | {"skip": "no active route"}
    data, paths, coverage = build_samples(drive, perception=False)
    count = coverage["frames"]
    report.update(
        frames=count,
        sampled=coverage["samples"],
        route_points=coverage["route_target_points"],
        review_excluded=coverage["review_excluded_points"],
    )
    # Test replay includes every matched sample, even without a trusted future label.
    use = data["nodes"][..., 7].astype(bool) if replay else data["route_target_valid"]
    ids = np.flatnonzero(use.any(1))
    if not len(ids):
        return None, {}, report | {"skip": "no eligible route samples"}
    indices = data["frame"][ids]
    with closing(Video(drive, count)) as video:
        shape = video.shape
        report.update(shape=shape, fps=video.fps)
    with np.load(cache_path(drive)) as cache:
        masks = cache["masks"]
        if masks.shape != (len(data["frame"]), HEIGHT, WIDTH // 8):
            raise ValueError(f"Misaligned vehicle masks for {drive}")
        vehicles = np.unpackbits(masks[ids], axis=2).view(bool)

    offline = PREDICTIONS / "ipm_calibration" / drive_id(drive) / "calibration.json"
    cameras = calibrated_cameras if offline.exists() else frame_cameras
    labels, bins, valid, in_frame = [], [], [], []
    geometry = []
    for j, (i, seconds, pose, method, lens, *_) in enumerate(cameras(drive, indices, shape)):
        k = ids[j]
        if i != indices[j] or abs(data["seconds"][k] - seconds) > 1e-5:
            raise ValueError(f"Camera and route out of sync at {i}")
        uv, grid, mask, inside = targets(
            pose, shape, lens, data["driven_xy"][k], data["route_target_valid"][k], vehicles[j]
        )
        labels.append(uv)
        bins.append(grid)
        valid.append(mask)
        in_frame.append(inside)
        if baseline:
            plan, covered = project(pose, shape, lens, sample(paths[k]))
            geometry.append(np.where(covered[:, None], plan, np.nan))
    if len(valid) != len(ids):
        raise ValueError(f"Incomplete camera poses for {drive}")
    valid = np.stack(valid)
    report.update(
        camera=method,
        in_frame=int(np.sum(in_frame)),
        points=int(valid.sum()),
        views=int(valid.any(1).sum()),
    )
    if not replay and not valid.any():
        return None, {}, report | {"skip": "no visible targets"}

    rows = np.arange(len(ids)) if replay else np.flatnonzero(valid.any(1))
    keep = ids[rows]
    rgb = np.empty((len(keep), RGB_SIZE[1], RGB_SIZE[0], 3), dtype=np.uint8)
    for j, raw in enumerate(frames(drive, indices[rows], count)):
        rgb[j] = cv2.resize(raw, RGB_SIZE, interpolation=cv2.INTER_AREA)[..., ::-1]
    batch = Samples(
        torch.from_numpy(rgb).permute(0, 3, 1, 2),
        torch.from_numpy(data["nodes"][keep]),
        torch.from_numpy(data["arms"][keep]),
        torch.from_numpy(np.stack(bins)[rows]),
        torch.from_numpy(valid[rows]),
    )
    meta = dict(
        frame=indices[rows],
        seconds=data["seconds"][keep],
        target_px=np.stack(labels)[rows],
        shape=np.array(shape),
    )
    if baseline:
        meta["geometry_px"] = np.stack(geometry)[rows]
    if replay:
        meta["vehicles"] = vehicles
    return batch, meta, report
