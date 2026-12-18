"""Train on whole drives. Future motion is used only for weak supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from drive_paths import PREDICTIONS, drive_id, mark_trained, resolve_drive
from osm_route import DEFAULT_TILES, plan
from planned_route import PlannedRoute
from replay_planned import frames, recorded_routes

from .ribbon_net import (
    DISTANCES,
    HORIZON,
    MotionNavigator,
    RibbonNet,
    apply_delta,
    corrected,
    graph,
    sample,
)
from .ribbon_predict import DEFAULT_MODEL
from .ribbon_vision import STRIDE, cache_path


def load_plan(drive, filename):
    folder = PREDICTIONS / drive_id(drive)
    path = drive / filename
    if not path.exists() and filename == "route.json" and not (drive / "routes.csv").exists():
        path = folder / "planned_route.geojson"
    feature = json.loads(path.read_text())
    props = feature.get("properties", {})
    # Legacy captures have only a polyline. Use routing metadata only when
    # the regenerated plan exactly matches every vertex, never the GPS trace.
    if "junctions" not in props and props.get("source") == "Valhalla auto":
        xy = feature["geometry"]["coordinates"]
        stops = [(p["lat"], p["lon"]) for p in props.get("stops", [])]
        if not stops:
            stops = [xy[0][::-1], xy[-1][::-1]]
        new = plan(DEFAULT_TILES, stops)
        if new["geometry"]["coordinates"] == xy:
            props["junctions"] = new["properties"]["junctions"]
        else:
            print(f"Using path edges only for {drive.name}. Local routing differs.")
    return PlannedRoute.from_geojson(feature)


def timeline(drive):
    if (drive / "routes.csv").exists():
        routes = recorded_routes(drive, load_plan)
    else:
        routes = {0: load_plan(drive, "route.json")}
    nav = MotionNavigator()
    for i, t in frames(drive, nav):
        if i in routes:
            nav.set_route(routes[i])
        yield i, t, nav


def trusted_distances(truth, indices, boundaries):
    """Mask future targets across a lost match or change of active plan.

    GPS is sampled around once a second. The car may already be taking
    another branch before the matcher notices. Back up two seconds or
    15 metres, whichever covers more distance. Only used for labels.
    """
    if not boundaries:
        return np.ones((len(indices), len(DISTANCES)), dtype=bool)
    before = np.interp(truth.time[boundaries] - 2.0, truth.time, truth.distance)
    cutoff = np.minimum(before, truth.distance[boundaries] - 15.0)
    next_change = np.searchsorted(boundaries, indices, side="right")
    remaining = np.r_[cutoff, np.inf][next_change] - truth.distance[indices]
    return DISTANCES <= remaining[:, None]


def examples(drive):
    """Construct route/IMU examples and label masks without decoding video."""
    from trajectory import Trajectory

    truth = Trajectory.load(drive)
    rows, boundaries = [], []
    active = None
    for i, t, nav in timeline(drive):
        route = nav.route if nav.status(t) == "matched" else None
        if active is not None and active is not route:
            boundaries.append(i)
        active = route
        if i % STRIDE or active is None:
            continue
        path = nav.ahead(t)
        label = truth.ahead(i, HORIZON + 1)
        if path is None or label is None:
            continue
        valid = DISTANCES <= min(path[0][-1], label[0][-1])
        if not valid.any():
            continue
        nodes, arms, _ = graph(nav.route, nav.progress, nav.heading, path)
        rows.append((i, nodes, arms, nav.window(t), sample(label), valid, nav.speed, path))
    trusted = trusted_distances(truth, [r[0] for r in rows], boundaries)
    for row, mask in zip(rows, trusted):
        i, nodes, arms, motion, target, valid, speed, path = row
        yield i, nodes, arms, motion, target, valid, speed, path, valid & mask


def dataset(drive):
    with np.load(cache_path(drive)) as cached:
        images = cached["images"]
    rows, paths = [], []
    excluded = 0
    for i, nodes, arms, motion, target, valid, speed, path, usable in examples(drive):
        excluded += int((valid & ~usable).sum())
        if not usable.any():
            continue
        rows.append((nodes, arms, images[i // STRIDE] / 255.0, motion, target, usable, speed))
        paths.append(path)
    if excluded:
        print(
            f"{drive.name}: excluded {excluded} distance targets near route changes or lost matches."
        )
    if not rows:
        raise ValueError(f"No matched samples in {drive}")
    tensors = tuple(torch.tensor(np.asarray(v), dtype=torch.float32) for v in zip(*rows))
    return tensors, paths


def loss(model, batch):
    nodes, arms, vision, imu, target, valid, speed = batch
    delta = model(nodes, arms, vision, imu)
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
def evaluate(model, data):
    tensors, paths = data
    nodes, arms, images, motion, target, valid, speed = tensors
    delta = model.eval()(nodes, arms, images, motion).numpy()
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
    return stats


def train(train_data, validation, epochs):
    inputs = train_data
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
