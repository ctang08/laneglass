"""Evaluate a frozen Ribbon 0.1 run. The test drive is opt-in."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.ribbon_net import DISTANCES
from drive_paths import drive_id, resolve_drive

from drives import load
from ribbon01 import MODES, Prediction, Ribbon01
from train import decode, metrics, predict, save_json


def sensitivity(model, data, meta, original):
    """Swap each input separately, using the same time-separated donor for both."""
    times = meta["seconds"]
    candidates = np.abs(times[:, None] - times[None, :]) >= 5
    rows = np.flatnonzero(candidates.any(1))
    if not len(rows):
        return {"views": 0, "reason": "no donor at least five seconds away"}
    rng = np.random.default_rng(42)
    donors = np.array([rng.choice(np.flatnonzero(candidates[i])) for i in rows])
    result = dict(frame=meta["frame"][rows].tolist(), donor=meta["frame"][donors].tolist())
    both = (data.valid[rows] & original.planned[donors]).numpy() & (DISTANCES <= 45)
    result.update(views=int(both.any(1).sum()), points=int(both.sum()))
    if not both.any():
        return result
    target = meta["target_px"][rows]
    _, reference = decode(original, meta["shape"])
    result["original_px"] = float(np.linalg.norm(reference[rows] - target, axis=-1)[both].mean())
    for key, rgb, route in (("camera", donors, rows), ("map", rows, donors)):
        swapped = data._replace(rgb=data.rgb[rgb], nodes=data.nodes[route], arms=data.arms[route])
        _, changed = decode(predict(model, swapped, "cpu"), meta["shape"])
        shift = np.linalg.norm(changed - reference[rows], axis=-1)
        error = np.linalg.norm(changed - target, axis=-1)
        result[key] = dict(shift_px=float(shift[both].mean()), error_px=float(error[both].mean()))
    return result


@torch.inference_mode()
def evaluate(model, drive, directory, *, test):
    data, meta, coverage = load(drive, baseline=True, replay=test)
    if data is None or not data.valid.any():
        raise ValueError(f"No scoreable targets for {drive}")
    pred, nll = predict(model, data, "cpu", score_loss=True)
    paths, best = decode(pred, meta["shape"])
    scores = metrics(pred, data, meta)
    scores.update(coverage=coverage, predicted_views=len(best), nll_per_point=nll)
    if not test:
        scores["swaps"] = sensitivity(model, data, meta, pred)
    # Verify the complete spatial softmax in bounded chunks. Save the exact factors
    # so a replay doesn't require a dense, gigabyte-sized file.
    max_error = 0.0
    for start in range(0, len(best), 8):
        part = Prediction(*(v[start : start + 8] for v in pred))
        mass = part.pixels().sum((-1, -2))
        torch.testing.assert_close(mass, part.planned.float(), atol=2e-5, rtol=0)
        max_error = max(max_error, float((mass - part.planned.float()).abs().max()))
    scores["max_pixel_mass_error"] = max_error
    scores["max_path_mass_error"] = float((pred.probabilities.sum(1) - 1).abs().max())
    torch.testing.assert_close(pred.probabilities.sum(1), torch.ones(len(best)))
    scores["mean_top_probability"] = float(pred.probabilities.amax(1).mean())
    scores["top_mode_counts"] = pred.probabilities.argmax(1).bincount(minlength=MODES).tolist()
    np.savez_compressed(
        directory / "predictions.npz",
        **meta,
        **pred._asdict(),
        paths_px=paths,
        best_px=best,
        valid=data.valid,
        distances_m=DISTANCES,
    )
    save_json(directory / "scores.json", scores)
    print(directory, {k: v for k, v in scores.items() if k != "swaps"})
    if not test:
        print({k: v for k, v in scores["swaps"].items() if k not in ("frame", "donor")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--test", action="store_true", help="score the reserved drive")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    checkpoint = torch.load(args.run / "model.pt", map_location="cpu", weights_only=True)
    held_out = {checkpoint["validation"], checkpoint["test"]}
    if len(held_out) != 2 or held_out.intersection(checkpoint["train"]):
        parser.error("Training, validation and test must use distinct recordings")
    group = "test" if args.test else "validation"
    drive = resolve_drive(checkpoint[group])
    if drive_id(drive) != checkpoint[group]:
        parser.error("Recording identity differs from training manifest")
    model = Ribbon01()
    model.load_state_dict(checkpoint["model"])
    directory = args.run / group
    directory.mkdir(exist_ok=False)
    evaluate(model, drive, directory, test=args.test)


if __name__ == "__main__":
    main()
