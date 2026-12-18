"""Compare navigation inputs with paired LaneFuse fits on the original split."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from drive_paths import drive_id

from .compare_lane_fuse import ROOT, prepare, reference_split
from .lane_features import LANE_SHA, PLANNER_SHA, RouteEncoder, digest, lane_session
from .lane_fuse import LaneFuse
from .ribbon_predict import DEFAULT_MODEL, load_model
from .train_ribbon import evaluate, train

SEEDS = (42, 43, 44, 45, 46)
EPOCHS = 15
HEAD_TO_HEAD = ("roadgraph", "planner")


class StationIDs(nn.Module):
    """Distinguish the 15 queries when the only route embedding is global."""

    def forward(self, nodes, arms):
        ids = torch.eye(nodes.size(1), 24, dtype=nodes.dtype, device=nodes.device)
        return ids[None] * nodes[..., 7:]


class NoPlanner(nn.Module):
    def forward(self, route):
        return route.new_zeros((len(route), 16))


def variant(reference, name):
    # Build everything first to keep shared initialization and the training RNG
    # identical. Removing the projection also removes its bias and normalization.
    model = LaneFuse(reference.imu)
    if name == "planner":
        model.graph = StationIDs()
    elif name == "roadgraph":
        model.route = NoPlanner()
    else:
        raise ValueError(f"Unknown navigation variant {name}")
    return model


def summarize(runs, names):
    """Average the errors of individual models, never ensemble predictions."""
    by_model = {name: {} for name in names}
    comparisons = {}
    for subset in ("validation", "test"):
        for horizon in ("5-45m", "50-75m", "turns_5-45m"):
            if horizon not in runs[0][subset]:
                continue
            key = f"{subset}_{horizon}"
            errors = {}
            for name in names:
                rows = {
                    r["seed"]: r[subset][horizon]["network_m"] for r in runs if r["name"] == name
                }
                errors[name] = np.array([rows[seed] for seed in SEEDS])
                by_model[name][key] = dict(
                    mean_m=float(errors[name].mean()), sd_m=float(errors[name].std(ddof=1))
                )
            comparisons[key] = {}
            for name in names[1:]:
                delta = errors[name] - errors["roadgraph"]
                comparisons[key][name] = dict(
                    mean_delta_m=float(delta.mean()),
                    deltas_m=delta.tolist(),
                    wins=int((delta < 0).sum()),
                )
    return dict(by_model=by_model, relative_to_roadgraph=comparisons)


def compare(directory, assets, reference_path, names):
    train_drive, val_drive, test_drive = reference_split(reference_path)
    directory.mkdir(parents=True, exist_ok=False)
    reference = load_model(reference_path).requires_grad_(False)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    planner = RouteEncoder.load(assets / "weights" / "planner.pth")
    lanes = lane_session(assets / "weights" / "lanes.onnx")
    cache = assets / "features"
    training = prepare(train_drive, lanes, planner, cache)
    validation = prepare(val_drive, lanes, planner, cache)
    val_data = (validation.fusion, validation.paths)
    metadata = dict(
        epochs=EPOCHS,
        train=drive_id(train_drive),
        validation_drive=drive_id(val_drive),
        reference_sha256=digest(reference_path),
        planner_sha256=PLANNER_SHA,
        lane_sha256=LANE_SHA,
    )
    runs = []
    for seed in SEEDS:
        for name in names:
            print(f"Fitting {name}, seed {seed}", flush=True)
            torch.manual_seed(seed)
            model, epoch = train(training.fusion, val_data, EPOCHS, model=variant(reference, name))
            row = dict(
                name=name,
                seed=seed,
                epoch=epoch,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                validation=evaluate(model, val_data),
                checkpoint=f"{name}-{seed}.pt",
            )
            torch.save(
                dict(**metadata, **row, model=model.state_dict()), directory / row["checkpoint"]
            )
            runs.append(row)

    # All configurations and checkpoints are fixed before accessing test features.
    test = prepare(test_drive, lanes, planner, cache)
    predictions = {}
    for row in runs:
        model = variant(reference, row["name"])
        state = torch.load(directory / row["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        scores, _, paths = evaluate(model, (test.fusion, test.paths), return_predictions=True)
        row["test"] = scores
        predictions[f'{row["name"]}_{row["seed"]}'] = paths
    np.savez_compressed(
        directory / "predictions.npz",
        frame=test.frames,
        seconds=test.seconds,
        target=test.fusion[-3].numpy(),
        valid=test.fusion[-2].numpy().astype(bool),
        **predictions,
    )
    if digest(reference_path) != metadata["reference_sha256"]:
        raise RuntimeError("Reference checkpoint changed during comparison")
    report = dict(
        **metadata,
        test_drive=drive_id(test_drive),
        seeds=SEEDS,
        variants=names,
        training=training.coverage(),
        validation=validation.coverage(),
        test=test.coverage(),
        summary=summarize(runs, names),
        runs=runs,
    )
    (directory / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for this comparison"
    )
    parser.add_argument("--assets", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    compare(args.output, args.assets, args.reference, HEAD_TO_HEAD)
