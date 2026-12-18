"""Fit LaneFuse on the single training drive in a RibbonNet run. Never move recordings."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from drive_paths import PREDICTIONS, drive_id, resolve_drive
from replay_navigation import Camera

from .lane_features import (
    LANE_SHA,
    PLANNER_SHA,
    RouteEncoder,
    digest,
    lane_cache,
    lane_session,
    route_input,
)
from .lane_fuse import LaneFuse, ground_samples
from .ribbon_net import DISTANCES, camera_with_tilt, sample
from .ribbon_predict import DEFAULT_MODEL, load_model
from .ribbon_vision import STRIDE, cache_path
from .train_ribbon import dataset, evaluate, timeline, train

ROOT = PREDICTIONS / "pretrained_fusion"


def reference_split(reference):
    meta = json.loads(reference.with_suffix(".json").read_text())
    saved = torch.load(reference, map_location="cpu", weights_only=True)
    if (
        len(meta["train_drives"]) != 1
        or meta["train_drives"] != saved["train"]
        or meta["validation"]["drive"] != saved["validation"]
        or meta["epoch"] != saved["epoch"]
    ):
        raise ValueError("Expected a matching single-drive RibbonNet checkpoint and report")
    names = [*saved["train"], saved["validation"], meta["test"]["drive"]]
    drives = [resolve_drive(k) for k in names]
    if len({d.resolve() for d in drives}) != 3 or [drive_id(d) for d in drives] != names:
        raise ValueError("Expected distinct training, validation and test drives")
    return drives


@dataclass
class Comparison:
    original: tuple
    fusion: tuple
    paths: list
    frames: np.ndarray
    seconds: np.ndarray

    def coverage(self):
        ground = self.fusion[4]
        visible = (ground[:, :, -2] > 0) & (ground[:, :, -1] == 0)
        detected = (ground[:, :, :4].amax(2) > 0) & visible
        return dict(
            samples=len(self.frames),
            valid_targets=int(self.original[-2].sum()),
            with_visible_boundary=int(detected.any(1).sum()),
        )


def prepare(drive, lanes, planner, cache_dir):
    """Both methods share the trainer's exact frame order, paths, labels and masks."""
    original, paths, frames = dataset(drive, with_frames=True)
    nodes, arms, _, motion, *labels = original
    curves, rgb = lane_cache(drive, lanes, cache_dir / drive_id(drive))
    rows = frames // STRIDE
    with np.load(cache_path(drive)) as cache:
        if (
            "surfaces" not in cache
            or len(curves) != len(rgb)
            or len(curves) != len(cache["masks"])
            or len(curves) != len(cache["surfaces"])
        ):
            raise ValueError("Expected frame-aligned dense YOLOP and UFLDv2 caches")
        surfaces, vehicles = cache["surfaces"][rows], cache["masks"][rows]
    wanted = set(frames)
    # Only the camera and plan available at the frame. No offline Kalman poses.
    poses = [
        (i, t, camera_with_tilt(Camera(), nav.pitch()))
        for i, t, nav in timeline(drive)
        if i in wanted
    ]
    if not np.array_equal([p[0] for p in poses], frames):
        raise ValueError("Camera and training frames disagree")
    patches = []
    for k, index in enumerate(rows):
        patches.append(
            ground_samples(
                paths[k],
                poses[k][2],
                curves[index],
                rgb[index],
                np.unpackbits(surfaces[k], axis=-1),
                np.unpackbits(vehicles[k], axis=-1),
            )
        )
    ground = torch.from_numpy(np.stack(patches))
    tokens = torch.from_numpy(np.stack([route_input(p) for p in paths]))
    with torch.no_grad():
        route = torch.cat([planner(batch) for batch in tokens.split(64)])
    fusion = (nodes, arms, route, motion, ground, *labels)
    data = Comparison(original, fusion, paths, frames, np.array([p[1] for p in poses]))
    print(data.coverage(), flush=True)
    return data


def paired_scores(data, baseline, model, directory):
    old, old_delta, old_xy = evaluate(
        baseline, (data.original, data.paths), return_predictions=True
    )
    new, new_delta, new_xy = evaluate(model, (data.fusion, data.paths), return_predictions=True)
    target, valid = data.original[-3].numpy(), data.original[-2].numpy().astype(bool)
    plan = np.stack([sample(p) for p in data.paths])
    xy = {"geometry": plan, "ribbon": old_xy, "fusion": new_xy}
    errors = {name: np.linalg.norm(points - target, axis=2) for name, points in xy.items()}
    per_distance = []
    for j, distance in enumerate(DISTANCES):
        keep = valid[:, j]
        if keep.any():
            per_distance.append(
                dict(
                    distance_m=int(distance),
                    pairs=int(keep.sum()),
                    **{k: float(v[keep, j].mean()) for k, v in errors.items()},
                )
            )
    np.savez_compressed(
        directory / "predictions.npz",
        frame=data.frames,
        valid=valid,
        seconds=data.seconds,
        target=target,
        **xy,
        ribbon_delta=old_delta,
        fusion_delta=new_delta,
    )
    return dict(**data.coverage(), ribbon_net=old, lane_fuse=new, by_distance=per_distance)


def run(reference, directory, assets, epochs):
    train_drive, val_drive, test_drive = reference_split(reference)
    directory.mkdir(parents=True, exist_ok=False)
    baseline = load_model(reference)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    planner = RouteEncoder.load(assets / "weights" / "planner.pth")
    lanes = lane_session(assets / "weights" / "lanes.onnx")
    cache = assets / "features"
    print("Preparing training and validation inputs", flush=True)
    training = prepare(train_drive, lanes, planner, cache)
    validation = prepare(val_drive, lanes, planner, cache)
    torch.manual_seed(42)
    model, selected = train(
        training.fusion, (validation.fusion, validation.paths), epochs, model=LaneFuse(baseline.imu)
    )
    info = dict(
        architecture="LaneFuse-v1",
        seed=42,
        epochs=epochs,
        epoch=selected,
        train=drive_id(train_drive),
        validation=drive_id(val_drive),
        reference_sha256=digest(reference),
        planner_sha256=PLANNER_SHA,
        lane_sha256=LANE_SHA,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    checkpoint = directory / "lane_fuse.pt"
    torch.save(dict(**info, model=model.state_dict()), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    print(f"Selected epoch {selected}. Preparing test drive.", flush=True)
    result = dict(
        **info,
        training=training.coverage(),
        validation_scores=evaluate(model, (validation.fusion, validation.paths)),
        test=drive_id(test_drive),
    )
    test = prepare(test_drive, lanes, planner, cache)
    result["test_scores"] = paired_scores(test, baseline, model, directory)
    (directory / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ("ribbon_net", "lane_fuse"):
        print(key, result["test_scores"][key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--assets", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a positive epoch count and a new output directory")
    run(args.reference, args.output, args.assets, args.epochs)
