"""Pretrain the Ribbon 0.12 lane detector on Mini road and paint labels."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mini import TOWNS, prepare, read_image
from ribbon012 import RGB_SIZE, visual_encoder
from storage012 import WEIGHTS, create_run, save_json

CLASSES = ("other", "road", "road_line")
TASK = "Bench2Drive Mini road and road-line segmentation"


def masks(semantic):
    """Preserve fractional paint coverage when lines are thinner than an RGB pixel."""
    return np.stack(
        [
            cv2.resize((semantic == tag).astype(np.float32), RGB_SIZE, interpolation=cv2.INTER_AREA)
            for tag in (1, 24)
        ]
    )


def targets(coverage):
    other = (1 - coverage.sum(1, keepdim=True)).clamp_min(0)
    return torch.cat((other, coverage), dim=1)


def decode_pair(item):
    clip, i = item
    bgr = cv2.resize(read_image(clip, i), RGB_SIZE, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    return rgb, masks(read_image(clip, i, semantic=True))


def dataset(clips, split):
    if split not in ("train", "validation"):
        raise ValueError("Segmentation pretraining is restricted to train and validation")
    pairs = []
    for town in TOWNS[split]:
        clip = clips[town]
        image_ids = sorted(p.stem for p in (clip / "camera/rgb_front").glob("*.jpg"))
        mask_ids = sorted(p.stem for p in (clip / "camera/semantic_front").glob("*.png"))
        if not image_ids or image_ids != mask_ids:
            raise ValueError(f"Unpaired images and masks in {town}")
        pairs.extend((clip, int(i)) for i in image_ids)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rgb, coverage = zip(*pool.map(decode_pair, pairs))
    print(f"{split}: {len(rgb)} unique frames", flush=True)
    return torch.from_numpy(np.stack(rgb)), torch.from_numpy(np.stack(coverage))


class Segmenter(nn.Module):
    """Use only the final encoder tokens so the temporary head cannot bypass them."""

    def __init__(self):
        super().__init__()
        self.visual = visual_encoder()
        self.head = nn.Sequential(
            nn.Conv2d(48, 128, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 96, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, len(CLASSES) * 16, 3, padding=1),
            nn.PixelShuffle(4),
        )

    def forward(self, rgb):
        tokens = self.visual(rgb * 2 - 1)
        return self.head(tokens)[:, :, : RGB_SIZE[1], : RGB_SIZE[0]]


def load_segmenter(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["task"] != TASK
        or state["classes"] != CLASSES
        or state["version"]
        not in ("Ribbon 0.10", "Ribbon 0.12", "Ribbon 0.11", "Ribbon 0.1", "Ribbon 0.2")
        or any(state[s] != TOWNS[s] for s in ("train", "validation"))
    ):
        raise ValueError("Incompatible Mini segmentation checkpoint or split")
    model = Segmenter()
    model.load_state_dict(state["model"])
    return model.eval(), state["epoch"]


def loss_fn(logits, target):
    # Road paint is sparse. Balance coverage-weighted cross entropy with foreground Dice.
    weights = logits.new_tensor([1.0, 1.0, 5.0]).view(1, -1, 1, 1)
    ce = -(logits.log_softmax(1) * target * weights).sum(1).mean()
    p, truth = logits.softmax(1)[:, 1:], target[:, 1:]
    dims = (0, 2, 3)
    dice = (2 * (p * truth).sum(dims) + 1) / (p.sum(dims) + truth.sum(dims) + 1)
    return ce + 1 - dice.mean()


def iou(matrix):
    intersection = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    scores = intersection / np.maximum(union, 1)
    return dict(
        iou=dict(zip(CLASSES, scores.tolist())), mean_foreground_iou=float(scores[1:].mean())
    )


@torch.inference_mode()
def validate(model, data, device):
    model.eval()
    images, coverage = data
    matrix = np.zeros((3, 3), dtype=np.int64)
    for i in range(0, len(images), 48):
        rows = slice(i, i + 48)
        prediction = model(images[rows].to(device).float() / 255).argmax(1).cpu()
        truth = targets(coverage[rows]).argmax(1)
        matrix += np.bincount((truth * 3 + prediction).numpy().ravel(), minlength=9).reshape(3, 3)
    return iou(matrix)


def augment(images, target):
    # Apply spatial transforms to both tensors. Color changes affect the image only.
    flip = (torch.rand(len(images), 1, 1, 1) < 0.5).to(images.device)
    images = torch.where(flip, images.flip(-1), images)
    target = torch.where(flip, target.flip(-1), target)
    gain, bias = torch.rand(2, len(images), 1, 1, 1).to(images.device) - 0.5
    return (images * (1 + 0.4 * gain) + 0.2 * bias).clamp(0, 1), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bench2drive_mini"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    clips = prepare(args.root, args.download)
    images, coverage = dataset(clips, "train")
    val = dataset(clips, "validation")
    model = Segmenter().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0002)
    path = create_run(args.output) / "segmentation.pt"
    history = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=args.device)
        for idx in torch.randperm(len(images)).split(48):
            x, y = augment(
                images[idx].to(args.device).float() / 255, targets(coverage[idx].to(args.device))
            )
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * len(idx)
        schedule.step()
        metrics = validate(model, val, args.device)
        mean_loss = total.item() / len(images)
        if not np.isfinite(mean_loss):
            raise ValueError("Non-finite segmentation loss")
        history.append(dict(epoch=epoch, train_loss=mean_loss, validation=metrics))
        print(epoch, round(mean_loss, 4), metrics, flush=True)
        if metrics["mean_foreground_iou"] > best:
            best, selected = metrics["mean_foreground_iou"], epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    state = dict(
        task=TASK,
        version="Ribbon 0.12",
        epoch=selected,
        seed=args.seed,
        classes=CLASSES,
        train=TOWNS["train"],
        validation=TOWNS["validation"],
    )
    with path.open("xb") as stream:
        torch.save(dict(model=weights, **state), stream)
    save_json(
        args.output / "training.json",
        dict(
            **state,
            device=args.device,
            train_frames=len(images),
            validation_frames=len(val[0]),
            history=history,
            checkpoint=str(path.relative_to(WEIGHTS)),
        ),
    )
    print(f"Selected segmentation epoch {selected} on validation. Saved {path}", flush=True)


if __name__ == "__main__":
    main()
