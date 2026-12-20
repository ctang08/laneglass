"""Train Ribbon 0.1 and select a checkpoint using only the validation drive."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# The experiment folder contains a space and a dot. Run this file by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.ribbon_net import DISTANCES
from drive_paths import drive_folders, drive_id

from drives import Samples, load, split
from ribbon01 import HEIGHT, WIDTH, Prediction, Ribbon01, trajectory_nll


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def decode(pred, shape):
    """Select one whole path and convert grid cell centers to original video pixels."""
    grid = pred.paths.numpy()
    paths = (grid + 0.5) * (np.asarray(shape)[::-1] / [WIDTH, HEIGHT]) - 0.5
    best = pred.probabilities.argmax(1).numpy()
    return paths, paths[np.arange(len(best)), best]


def metrics(pred, data, meta):
    valid = data.valid.numpy()
    _, best = decode(pred, meta["shape"])
    error = np.linalg.norm(best - meta["target_px"], axis=-1)
    turning = (np.abs(data.nodes.numpy()[:, :6, 3]).sum(1) > np.radians(25)) & valid[:, 5]
    stats = dict(views=int(valid.any(1).sum()), turn_views=int(turning.sum()))
    for name, subset in (("5-45m", DISTANCES <= 45), ("50-75m", DISTANCES > 45)):
        use = valid & subset
        if not use.any():
            continue
        values = error[use]
        row = dict(
            points=len(values),
            mean_px=float(values.mean()),
            median_px=float(np.median(values)),
            p95_px=float(np.percentile(values, 95)),
        )
        if "geometry_px" in meta:
            map_error = np.linalg.norm(meta["geometry_px"] - meta["target_px"], axis=-1)
            common = use & np.isfinite(map_error)
            if common.any():
                row["paired"] = dict(
                    points=int(common.sum()),
                    map_px=float(map_error[common].mean()),
                    model_px=float(error[common].mean()),
                )
        stats[name] = row
    return stats


@torch.inference_mode()
def predict(model, data, device, *, score_loss=False):
    model.eval()
    chunks = []
    nll = 0.0
    for i in range(0, len(data.rgb), 64):
        rows = slice(i, i + 64)
        inputs = data.inputs(rows, device)
        logits = model.logits(*inputs)
        batch = Prediction.from_logits(logits, inputs[1])
        chunks.append(tuple(t.cpu() for t in batch))
        if score_loss:
            valid = data.valid[rows].to(device)
            loss = trajectory_nll(logits, data.target[rows].to(device), valid)
            nll += float(loss) * int(valid.sum())
    pred = Prediction(*(torch.cat(parts) for parts in zip(*chunks)))
    if score_loss:
        return pred, nll / int(data.valid.sum())
    return pred


def fit(train, val, meta, args):
    model = Ribbon01().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0002)
    history = []
    best = float("inf")
    weights = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=args.device)
        for idx in torch.randperm(len(train.rgb)).split(96):
            optimizer.zero_grad(set_to_none=True)
            outputs = model.logits(*train.inputs(idx, args.device))
            mask = train.valid[idx].to(args.device)
            loss = trajectory_nll(outputs, train.target[idx].to(args.device), mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * mask.sum()
        schedule.step()
        nll = total.item() / train.valid.sum().item()
        stats = metrics(predict(model, val, args.device), val, meta)
        score = stats["5-45m"]["mean_px"]
        if not np.isfinite([nll, score]).all():
            raise ValueError("Non-finite training loss or validation error")
        history.append(dict(epoch=epoch, nll_per_point=nll, validation=stats))
        if score < best:
            selected, best = epoch, score
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"Epoch {epoch:2}   train NLL {nll:.4f}   validation 5-45 m {score:.2f} px", flush=True
        )
    return weights, selected, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new local run directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    candidates, val_drive, test_drive = split(drive_folders())
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(seed=args.seed, device=args.device, train=[], reserved_test=drive_id(test_drive))
    batches = []
    for drive in candidates:
        batch, _, info = load(drive)
        report["train"].append(info)
        print(info, flush=True)
        if batch is not None:
            batches.append(batch)
    if not batches:
        raise ValueError("No usable training targets")
    train = Samples(*(torch.cat(parts) for parts in zip(*batches)))
    del batches, batch
    val, meta, report["validation"] = load(val_drive)
    if val is None or not val.valid[:, DISTANCES <= 45].any():
        raise ValueError("No usable validation targets within 45 m")
    print("Validation", report["validation"], flush=True)
    report.update(views=len(train.rgb), points=int(train.valid.sum()))
    save_json(args.output / "coverage.json", report)
    weights, epoch, history = fit(train, val, meta, args)
    checkpoint = dict(
        model=weights,
        epoch=epoch,
        seed=args.seed,
        version="Ribbon 0.1",
        train=[row["drive"] for row in report["train"] if "skip" not in row],
        validation=drive_id(val_drive),
        test=drive_id(test_drive),
    )
    torch.save(checkpoint, args.output / "model.pt")
    save_json(args.output / "training.json", dict(epoch=epoch, history=history))
    print(f"Selected epoch {epoch} on validation. Saved {args.output / 'model.pt'}")


if __name__ == "__main__":
    main()
