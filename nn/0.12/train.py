"""Train Ribbon 0.12 on paired Mini projections from causal pose estimation."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.shared.road_graph import DISTANCES
from mini import prepare, TOWNS, OFFSETS
from pretrain import load_segmenter
from samples import AuditedTargets, load_split, pose_metrics
from storage012 import create_run, save_checkpoint, save_json
from ribbon012 import HEIGHT, WIDTH, Prediction, Ribbon012, trajectory_nll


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
        batch = Prediction.from_logits(logits, inputs[1], inputs[3])
        chunks.append(tuple(t.cpu() for t in batch))
        if score_loss:
            valid = data.valid[rows].to(device)
            loss = trajectory_nll(logits, data.target[rows].to(device), valid)
            nll += float(loss) * int(valid.sum())
    pred = Prediction(*(torch.cat(parts) for parts in zip(*chunks)))
    if score_loss:
        return pred, nll / int(data.valid.sum())
    return pred


def fit(train, val, meta, args, *, blank_rgb, detector):
    torch.manual_seed(args.seed)
    model = Ribbon012(blank_rgb=blank_rgb)
    model.visual.load_state_dict(detector.visual.state_dict())
    return fit_model(model, train, val, meta, args)


def fit_model(model, train, val, meta, args):
    """Use the same optimization and validation rule with any Ribbon visual front end."""
    model.to(args.device)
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
    parser.add_argument("--root", type=Path, default=Path("data/bench2drive_mini"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--segmenter", type=Path, required=True)
    parser.add_argument("--ribbons", type=Path, help="Mini simulator ribbon export directory")
    parser.add_argument("--exclude-points", type=Path, help="flagged_points.csv for this export")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument(
        "--blank-control", action="store_true", help="blank only the second RGB branch"
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Expected positive epochs")
    if bool(args.ribbons) != bool(args.exclude_points):
        parser.error("Provide --ribbons and --exclude-points together")
    audited = AuditedTargets(args.ribbons, args.exclude_points) if args.ribbons else None
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    detector, epoch = load_segmenter(args.segmenter)
    detector.requires_grad_(False)
    clips = prepare(args.root, args.download)
    weight_dir = create_run(args.output)
    report = dict(
        source="Bench2Drive Mini",
        version="Ribbon 0.12",
        towns=TOWNS,
        offsets_m=OFFSETS,
        detector_epoch=epoch,
        seed=args.seed,
        device=args.device,
        supervision=audited.signature if audited else None,
    )

    def split(name):
        batch, meta, poses, coverage = load_split(clips, name, detector, audited=audited)
        report[name] = dict(
            coverage=coverage,
            poses=pose_metrics(poses),
            views=len(batch.rgb),
            points=int(batch.valid.sum()),
        )
        np.savez_compressed(args.output / f"{name}_poses.npz", **poses)
        print(name, report[name]["poses"], flush=True)
        return batch, meta

    train, _ = split("train")
    val, meta = split("validation")
    save_json(args.output / "coverage.json", report)
    for blank in [False, True] if args.blank_control else [False]:
        directory = args.output
        if blank:
            directory = args.output / "blank"
            directory.mkdir()
            print("Blanking the second RGB branch. Lane detection stays active.", flush=True)
        weights, selected, history = fit(train, val, meta, args, blank_rgb=blank, detector=detector)
        checkpoint = dict(
            model=weights,
            detector=detector.state_dict(),
            version=report["version"],
            source=report["source"],
            epoch=selected,
            blank_rgb=blank,
            seed=args.seed,
            offsets_m=OFFSETS,
            supervision=report["supervision"],
            detector_epoch=epoch,
            **TOWNS,
        )
        save_checkpoint(directory, weight_dir, checkpoint, history)


if __name__ == "__main__":
    main()
