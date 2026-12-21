"""Keep version-local checkpoints separate from run reports."""

import json
from pathlib import Path
import torch

WEIGHTS = Path(__file__).resolve().parent / "weights"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def create_run(output):
    """Reserve one unique run name for both checkpoints and reports."""
    weights = WEIGHTS / output.resolve().name
    if weights.exists():
        raise FileExistsError(f"Choose a different run name. Weights already exist in {weights}")
    output.mkdir(parents=True, exist_ok=False)
    weights.mkdir(parents=True, exist_ok=False)
    return weights


def save_checkpoint(directory, weights, checkpoint, history):
    folder = weights / "blank" if checkpoint["blank_rgb"] else weights
    folder.mkdir(exist_ok=True)
    path = folder / "model.pt"
    with path.open("xb") as stream:
        torch.save(checkpoint, stream)
    epoch = checkpoint["epoch"]
    save_json(
        directory / "training.json",
        dict(epoch=epoch, history=history, checkpoint=str(path.relative_to(WEIGHTS))),
    )
    print(f"Selected epoch {epoch} on validation. Saved {path}", flush=True)
