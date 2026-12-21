"""Replay sensor streams chronologically, then join fixed expert targets for supervision."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2
import numpy as np
import torch

from mini import (
    OFFSETS,
    SHAPE,
    TOWNS,
    calibration,
    labels,
    observation,
    plan,
    read_image,
    records,
    reference,
)
from pipeline import reproject, resize_rgb, update
from pose import Tracker, lane_centers, wrap
from nn.shared.road_graph import DISTANCES
from ribbon012 import HEIGHT, WIDTH


class AuditedTargets:
    """Read exported supervision and mask individual audit rows without editing the export."""

    def __init__(self, root, exclusions):
        self.root = root
        manifest = (root / "manifest.json").read_bytes()
        info = json.loads(manifest)
        if info["source"] != "Bench2Drive Mini simulator poses" or info["version"] != "Ribbon 0.12":
            raise ValueError("Expected a Ribbon 0.12 Mini simulator export")
        self.clips = {(r["split"], r["town"]): r for r in info["recordings"]}
        raw = exclusions.read_bytes()
        self.signature = dict(
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),
            exclusions_sha256=hashlib.sha256(raw).hexdigest(),
        )
        self.flags = {}
        stations = {m: k for k, m in enumerate(DISTANCES)}
        for row in csv.DictReader(raw.decode().splitlines()):
            split, town = row["split"], row["town"]
            frame, m = int(row["frame"]), int(row["station_m"])
            clip = self.clips.get((split, town))
            if (
                town not in TOWNS.get(split, ())
                or not clip
                or not 0 <= frame < clip["frames"]
                or m not in stations
            ):
                raise ValueError(f"Unknown exclusion at {split}/{town}/{frame}/{m}m")
            flags = self.flags.setdefault(town, {})
            key = frame, stations[m]
            if key in flags:
                raise ValueError(f"Duplicate exclusion at {town}/{frame}/{m}m")
            flags[key] = int(row["column"]), int(row["row"])
        if not self.flags:
            raise ValueError("Empty point exclusion list")

    def load(self, split, town, clip, frames):
        record = self.clips[split, town]
        if record["frames"] != frames or record["clip"] != clip.name:
            raise ValueError(f"Wrong export for {town}")
        with np.load(self.root / split / town / "stations.npz") as data:
            uv, bins, valid = data["uv"], data["target"], data["target_valid"]
            if (
                not np.array_equal(data["frame"], np.arange(frames))
                or not np.array_equal(data["stations_m"], DISTANCES)
                or not np.array_equal(data["shape"], SHAPE)
                or not np.array_equal(data["grid_shape"], [HEIGHT, WIDTH])
                or valid.dtype != bool
                or valid.shape != (frames, len(DISTANCES))
                or uv.shape != (*valid.shape, 2)
                or bins.shape != uv.shape
            ):
                raise ValueError(f"Incompatible station layout for {town}")
        native = uv[valid]
        if (
            not np.isfinite(native).all()
            or (native < 0).any()
            or (native >= SHAPE[::-1]).any()
            or not np.array_equal(bins[valid], np.floor(native * [WIDTH, HEIGHT] / SHAPE[::-1]))
        ):
            raise ValueError(f"Invalid station coordinates in {town}")
        for key, pixel in self.flags.get(town, {}).items():
            if not valid[key] or not np.array_equal(np.floor(uv[key]), pixel):
                raise ValueError(f"Exclusion does not match an eligible target at {town}/{key}")
            valid[key] = False
            bins[key] = -1
        return uv, bins.astype(np.int64), valid


class Samples(NamedTuple):
    rgb: torch.Tensor
    nodes: torch.Tensor
    arms: torch.Tensor
    map_uv: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor

    def inputs(self, rows, device):
        rgb, nodes, arms, uv = [t[rows].to(device) for t in self[:4]]
        return rgb.float() / 255, nodes, arms, uv


@torch.inference_mode()
def detect(segmenter, clip, data):
    """Segmentation has no temporal state, so independent image passes can be batched."""

    def image(i):
        return resize_rgb(cv2.cvtColor(read_image(clip, i), cv2.COLOR_BGR2RGB))

    with ThreadPoolExecutor(max_workers=4) as pool:
        rgb = np.stack(list(pool.map(image, range(len(data)))))
    lanes = []
    for start in range(0, len(rgb), 32):
        batch = torch.from_numpy(rgb[start : start + 32]).float() / 255
        probabilities = segmenter(batch).softmax(1).numpy()
        for i, prob in enumerate(probabilities, start):
            camera = calibration(data[i]["sensors"]["CAM_FRONT"])
            lanes.append(lane_centers(prob, camera))
    return rgb, lanes


def replay_poses(data, route, lanes):
    filters = [Tracker(route) for _ in OFFSETS]
    for i, obs in enumerate(lanes):
        cam = calibration(data[i]["sensors"]["CAM_FRONT"])
        variants = []
        for tracker, offset in zip(filters, OFFSETS):
            reading = observation(data[i], i, offset)
            state, corrected = update(tracker, reading, cam, obs)
            raw = reproject(route, state.navigation, cam)
            variants.append((state, raw, corrected))
        yield variants


def generated_targets(clip, data, route, truth, trace, distance):
    def semantic(j):
        return read_image(clip, j, semantic=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, mask in enumerate(pool.map(semantic, range(len(data)))):
            cam = data[i]["sensors"]["CAM_FRONT"]
            _, ref_path = route.local(truth[i])
            yield labels(trace, distance, i, cam, ref_path, mask)[:3]


def load_split(clips, split, segmenter, *, audited=None):
    rows, meta, poses = [], [], []
    coverage = {}
    for town in TOWNS[split]:
        clip = clips[town]
        data = records(clip)
        route = plan(data)
        rgb, lanes = detect(segmenter, clip, data)
        # Compute all model inputs before reading future positions or the semantic masks.
        variants = list(replay_poses(data, route, lanes))
        truth, trace, distance = reference(data)
        counts = dict(
            frames=len(data), pairs=sum(len(l) > 0 for l in lanes), retained=0, eligible=0, points=0
        )

        if audited is None:
            targets = generated_targets(clip, data, route, truth, trace, distance)
        else:
            targets = zip(*audited.load(split, town, clip, len(data)), strict=True)
            counts["excluded"] = len(audited.flags.get(town, {}))

        for i, (target, bins, valid) in enumerate(targets):
            counts["eligible"] += int(valid.sum())
            for offset, (state, base, corrected) in zip(OFFSETS, variants[i]):
                poses.append(
                    dict(
                        town=town,
                        frame=i,
                        offset=offset,
                        truth=truth[i],
                        navigation=state.navigation,
                        corrected=state.corrected,
                        support=state.support,
                    )
                )
                # Identical scored stations for both pose methods and all GPS variants.
                valid &= np.isfinite(base.pixels).all(1) & np.isfinite(corrected.pixels).all(1)
            if not valid.any():
                continue
            counts["retained"] += 1
            counts["points"] += int(valid.sum())
            for offset, (state, base, corrected) in zip(OFFSETS, variants[i]):
                rows.append((rgb[i], *corrected[:3], bins, valid))
                meta.append(
                    dict(
                        town=town,
                        frame=i,
                        offset=offset,
                        target_px=target,
                        navigation_px=base.pixels,
                        geometry_px=corrected.pixels,
                        support=state.support,
                    )
                )
        if not counts["points"]:
            raise ValueError(f"No usable labels in {town}")
        coverage[town] = counts
        print(town, counts, flush=True)

    def arrays(items):
        return {k: np.asarray([item[k] for item in items]) for k in items[0]}

    batch = Samples(*(torch.from_numpy(np.stack(col)) for col in zip(*rows)))
    return batch, dict(shape=SHAPE, **arrays(meta)), arrays(poses), coverage


def pose_metrics(poses):
    """Report on every sensor update, independently of trajectory label visibility."""
    result = {}
    truth = poses["truth"]
    right = np.column_stack((-np.sin(truth[:, 2]), np.cos(truth[:, 2])))
    for name, offset in zip(("unshifted", "gps_left", "gps_right"), OFFSETS):
        use = poses["offset"] == offset
        summary = dict(frames=int(use.sum()), aligned=int((poses["support"][use] > 0).sum()))
        for method in ("navigation", "corrected"):
            error = poses[method] - truth
            lateral = (error[:, :2] * right).sum(1)
            summary[method] = dict(
                position_m=float(np.linalg.norm(error[use, :2], axis=1).mean()),
                lateral_m=float(abs(lateral[use]).mean()),
                yaw_deg=float(np.degrees(abs(wrap(error[use, 2]))).mean()),
            )
        result[name] = summary
    return result
