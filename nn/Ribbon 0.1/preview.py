"""Replay the saved softmax paths and map on matched raw test frames."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.ribbon_vision import STRIDE
from drive_paths import resolve_drive
from replay_navigation import encoder

from drives import frames
from ribbon01 import Prediction

# OpenCV colors are BGR.
INK, MUTED = (247, 246, 240), (190, 180, 165)
PATHS = [(226, 145, 246), (255, 213, 60), (147, 235, 111)]
MAP, TRACE = (59, 168, 255), (255, 255, 255)
W, H = 768, 432
SIZE = (2 * W + 48, H + 156)


def panel(raw, row, arrays, heat):
    out = np.full((SIZE[1], SIZE[0], 3), (30, 23, 17), np.uint8)
    image = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
    left, right = image.copy(), image.copy()
    scale = np.array([W / raw.shape[1], H / raw.shape[0]])
    probs = arrays["probabilities"][row]
    best = probs.argmax()
    limit = arrays["distances_m"] <= 45
    planned = arrays["planned"][row] & limit
    valid = arrays["valid"][row] & limit

    def label(x, y, text, ink=INK, size=0.59, weight=1):
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, weight, cv2.LINE_AA)

    def line(view, points, active, ink, width):
        ids = np.flatnonzero(active & np.isfinite(points).all(1))
        for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            if len(run) < 2:
                continue
            curve = np.rint(points[run] * scale).astype(np.int32)
            cv2.polylines(view, [curve], False, (28, 22, 14), width + 2, cv2.LINE_AA)
            cv2.polylines(view, [curve], False, ink, width, cv2.LINE_AA)

    # Relative density is for display only. Preserve the unscaled probabilities on disk.
    alpha = cv2.resize(heat, (W, H))[..., None]
    left[:] = left * (1 - alpha) + np.array([255, 167, 60]) * alpha
    for k in np.argsort(probs):
        line(left, arrays["paths_px"][row, k], planned, PATHS[k], 4 if k == best else 2)
    line(right, arrays["geometry_px"][row], planned, MAP, 5)
    line(right, arrays["best_px"][row], planned, PATHS[best], 5)
    blocked = cv2.resize(
        arrays["vehicles"][row].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    left[blocked] = image[blocked]
    right[blocked] = image[blocked]
    for p in arrays["target_px"][row, valid]:
        center = tuple(np.rint(p * scale).astype(int))
        cv2.circle(right, center, 5, (28, 22, 14), -1, cv2.LINE_AA)
        cv2.circle(right, center, 3, TRACE, -1, cv2.LINE_AA)

    x = W + 32
    out[88 : 88 + H, 16 : 16 + W] = left
    out[88 : 88 + H, x : x + W] = right
    label(18, 33, "Ribbon 0.1   /   Camera probabilities", size=0.78, weight=2)
    for k, prob in enumerate(probs):
        label(18 + 172 * k, 67, f"Path {chr(65+k)}   {prob:.1%}", PATHS[k], 0.61)
    label(590, 67, "5 to 45 m", MUTED)
    label(x, 33, "Placement in the camera view", size=0.78, weight=2)
    label(x, 67, "Top path", PATHS[best])
    label(x + 123, 67, "Map", MAP)
    label(x + 204, 67, "Dots = reconstructed drive", TRACE)
    error = np.linalg.norm(arrays["best_px"][row, valid] - arrays["target_px"][row, valid], axis=1)
    score = f"{error.mean():.1f} px mean error" if len(error) else "Unscored"
    label(x + 550, 67, score)
    label(
        18,
        H + 115,
        f"Test drive   /   {arrays['seconds'][row]:.1f} s   /   Frame {arrays['frame'][row]}",
    )
    label(x, H + 115, f"{len(error)} scored points   /   Original pixel scale")
    label(
        18,
        H + 141,
        "Blue shading shows relative pixel density. Vehicle boxes hide the overlay.",
        MUTED,
        0.49,
    )
    label(x, H + 141, "Offline replay   /   Weak GPS and motion targets", MUTED, 0.49)
    label(x + 483, H + 141, "(c) OpenStreetMap contributors", MUTED, 0.49)
    return out


def preview(directory):
    info = json.loads((directory / "scores.json").read_text())["coverage"]
    drive = resolve_drive(info["drive"])
    with np.load(directory / "predictions.npz") as saved:
        arrays = dict(saved)
    ids = arrays["frame"]
    source = frames(drive, ids, info["frames"])
    near = arrays["distances_m"] <= 45
    with encoder(directory / "replay.mp4", info["fps"] / STRIDE, SIZE) as video:
        for i, raw in enumerate(source):
            pred = Prediction(*(torch.from_numpy(arrays[k][i : i + 1]) for k in Prediction._fields))
            pixels = pred.pixels()[0, near].numpy()
            heat = pixels.max(0)
            heat = 0.68 * np.sqrt(heat / max(heat.max(), 1e-12))
            view = panel(raw, i, arrays, heat)
            video.write(memoryview(view))
            if i == len(ids) // 2 and not cv2.imwrite(str(directory / "midpoint.jpg"), view):
                raise OSError("Could not write midpoint preview")
    print(f"Rendered {len(ids)} matched views to {directory / 'replay.mp4'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    preview(parser.parse_args().run / "test")
