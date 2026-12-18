"""Train on whole drives. Future motion is used only for weak supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from drive_paths import PREDICTIONS, drive_id, mark_trained, resolve_drive

from .prepare_drive import build_samples
from .ribbon_net import DISTANCES, RibbonNet, apply_delta, corrected, sample
from .ribbon_predict import DEFAULT_MODEL
from .ribbon_vision import STRIDE, cache_path

# Keep the replay and diagnostic imports used by existing scripts.
from .route_targets import load_plan, timeline, trusted_distances


def examples(drive, *, image_count=None):
    """Use the preparation masks and graph inputs without decoding legacy video."""
    data, paths, report = build_samples(drive, perception=False)
    if image_count is not None and report["samples"] != image_count:
        raise ValueError("Vision cache and timestamps disagree")
    valid = data["driven_valid"] & (data["nodes"][:, :, 7] > 0)
    for k in np.flatnonzero(valid.any(axis=1)):
        yield (
            data["frame"][k],
            data["nodes"][k],
            data["arms"][k],
            data["motion"][k],
            data["driven_xy"][k],
            valid[k],
            data["speed"][k],
            paths[k],
            data["route_target_valid"][k],
        )


def dataset(drive, *, with_frames=False):
    with np.load(cache_path(drive)) as cached:
        images = cached["images"]
    rows, paths, frames = [], [], []
    excluded = 0
    for i, nodes, arms, motion, target, valid, speed, path, usable in examples(
        drive, image_count=len(images)
    ):
        excluded += int((valid & ~usable).sum())
        if not usable.any():
            continue
        rows.append((nodes, arms, images[i // STRIDE] / 255.0, motion, target, usable, speed))
        paths.append(path)
        frames.append(i)
    if excluded:
        print(
            f"{drive.name}: excluded {excluded} distance targets at route boundaries or by review."
        )
    if not rows:
        raise ValueError(f"No matched samples in {drive}")
    tensors = tuple(torch.tensor(np.asarray(v), dtype=torch.float32) for v in zip(*rows))
    if with_frames:
        return tensors, paths, np.asarray(frames)
    return tensors, paths


def loss(model, batch):
    *inputs, target, valid, speed = batch
    nodes = inputs[0]
    delta = model(*inputs)
    pred = corrected(nodes, delta)
    # Reduce dominance of long red lights and distant, noisier GPS labels.
    weight = valid * torch.where(speed[:, None] < 1.0, 0.15, 1.0)
    weight = weight / (1 + nodes[:, :, 0] * 4)
    errors = F.smooth_l1_loss(pred, target, beta=0.75, reduction="none").sum(-1)
    # Penalize cutting a turn early even when the endpoints agree.
    origin = torch.zeros_like(pred[:, :1])
    dp = torch.diff(pred, dim=1, prepend=origin)
    dt = torch.diff(target, dim=1, prepend=origin)
    direction = (F.normalize(dp, dim=-1) - F.normalize(dt, dim=-1)).square().sum(-1)
    return ((errors + 10 * direction) * weight).sum() / weight.sum().clamp_min(
        1
    ) + 12 * delta.square().mean()


@torch.no_grad()
def evaluate(model, data, *, return_predictions=False):
    tensors, paths = data
    *inputs, target, valid, speed = tensors
    nodes = inputs[0]
    delta = model.eval()(*inputs).numpy()
    base = np.stack([sample(path) for path in paths])
    predicted = np.stack([sample(apply_delta(p, d)) for p, d in zip(paths, delta)])
    # Evaluate both methods on exactly the same valid (frame, distance) pairs.
    errors = [np.linalg.norm(x - target.numpy(), axis=-1) for x in (base, predicted)]
    valid = valid.numpy().astype(bool)
    turning = (abs(nodes[:, :6, 3]).sum(1) > np.radians(25)).numpy() & valid[:, 5]
    stats = {"samples": len(paths), "turn_samples": int(turning.sum())}
    for name, subset in [
        ("5-45m", DISTANCES <= 45),
        ("turns_5-45m", turning[:, None] & (DISTANCES <= 45)),
        ("50-75m", DISTANCES > 45),
        ("15m", DISTANCES == 15),
        ("30m", DISTANCES == 30),
    ]:
        mask = valid & subset
        if mask.any():
            stats[name] = dict(
                pairs=int(mask.sum()),
                geometry_m=float(errors[0][mask].mean()),
                network_m=float(errors[1][mask].mean()),
            )
    if return_predictions:
        return stats, delta, predicted
    return stats


def train(train_data, validation, epochs, *, model=None):
    inputs = train_data
    if model is None:
        model = RibbonNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    best, weights, selected = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(inputs[0])).split(64):
            optimizer.zero_grad()
            value = loss(model, tuple(v[idx] for v in inputs))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = evaluate(model, validation)["5-45m"]["network_m"]
        if score < best:
            best = score
            selected = epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch} validation 5-45 m error {score:.4f} m", flush=True)
    model.load_state_dict(weights)
    return model, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="training capture names")
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    drives = [resolve_drive(n) for n in [*args.train, args.validation, args.test]]
    if len({d.resolve() for d in drives}) != len(drives) or args.epochs < 1:
        parser.error("Use disjoint drives and at least one epoch")
    *train_drives, validation_drive, test_drive = drives
    torch.manual_seed(42)
    torch.set_num_threads(3)
    training = [dataset(d)[0] for d in train_drives]
    train_data = tuple(torch.cat(batch) for batch in zip(*training))
    validation = dataset(validation_drive)
    model, epoch = train(train_data, validation, args.epochs)
    train_ids = [drive_id(d) for d in train_drives]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "version": 1,
            "epoch": epoch,
            "train": train_ids,
            "validation": drive_id(validation_drive),
        },
        args.output,
    )
    stats = {
        "epoch": epoch,
        "train_drives": train_ids,
        "train_samples": len(train_data[0]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation": {"drive": drive_id(validation_drive), **evaluate(model, validation)},
        "test": {"drive": drive_id(test_drive), **evaluate(model, dataset(test_drive))},
    }
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    mark_trained(train_drives)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
