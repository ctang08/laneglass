"""Compare the 45 m geometric ribbon with the 75 m experimental neural ribbon."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from drive_paths import PREDICTIONS, drive_id, resolve_drive
from replay_navigation import Camera, draw, encoder
from replay_planned import PaintTracker

from .ribbon_net import camera_with_tilt, graph
from .ribbon_predict import DEFAULT_MODEL, Occlusion, gray, load_model, predict
from .ribbon_vision import STRIDE, cache_path
from .train_ribbon import timeline


def panel(frame, text, detail):
    result = np.full((532, 832, 3), (32, 24, 18), np.uint8)
    result[48:516] = cv2.resize(frame, (832, 468), interpolation=cv2.INTER_AREA)
    cv2.putText(result, text, (16, 31), 0, 0.69, (252, 247, 240), 2, cv2.LINE_AA)
    cv2.putText(result, detail, (440, 31), 0, 0.62, (255, 212, 147), 1, cv2.LINE_AA)
    return result


def render(drive, model, start, end):
    folder = PREDICTIONS / drive_id(drive)
    video = cv2.VideoCapture(str(drive / "video.mp4"))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or fps <= 0:
        raise ValueError("Cannot open recording")
    with np.load(cache_path(drive)) as cache:
        images = cache["images"]
        masks = np.unpackbits(cache["masks"], axis=2) * 255
    camera, paint, occlusion = Camera(), PaintTracker(), Occlusion()
    target = folder / "neural_comparison.mp4"
    count = 0
    try:
        # Render comparisons at half frame rate. Consume every sensor sample
        # and retain all 12-frame detector and 4-frame paint updates.
        with encoder(target, fps / 2, (1672, 552)) as stream:
            for i, t, nav in timeline(drive):
                if t >= end:
                    break
                if i % 2:
                    if not video.grab():
                        raise ValueError(f"Missing frame {i}")
                    continue
                ok, raw = video.read()
                if not ok:
                    raise ValueError(f"Missing frame {i}")
                if i % STRIDE == 0:
                    reference = gray(raw)
                if t < start:
                    continue
                base = raw.copy()
                neural = raw.copy()
                path = nav.ahead(t)
                hint = nav.status(t)
                if path is not None:
                    short = tuple(a[path[0] < 45] for a in path)
                    align = paint.update(i, raw, short, nav.speed)
                    draw(base, camera, short, nav.progress, None, align)
                    nodes, arms, hint = graph(nav.route, nav.progress, nav.heading, path)
                    predicted = predict(
                        model, path, (nodes, arms, nav.window(t)), images[i // STRIDE]
                    )
                    mask = occlusion.visible(raw, reference, masks[i // STRIDE])
                    draw(
                        neural,
                        camera_with_tilt(camera, nav.pitch()),
                        predicted,
                        nav.progress,
                        mask,
                        align,
                    )
                combined = np.full((552, 1672, 3), (32, 24, 18), np.uint8)
                combined[:532, :832] = panel(base, "GEOMETRY    /    45 m", f"{t:.1f} s")
                combined[:532, 840:] = panel(neural, "RIBBON NET    /    75 m", hint.upper())
                cv2.putText(
                    combined,
                    "RECORDED PREVIEW     /     NETWORK + TILT + VEHICLE MASK ON RIGHT",
                    (16, 538),
                    0,
                    0.55,
                    (230, 218, 205),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    combined,
                    "(c) OpenStreetMap contributors",
                    (1332, 538),
                    0,
                    0.58,
                    (230, 218, 205),
                    1,
                    cv2.LINE_AA,
                )
                stream.write(memoryview(combined))
                count += 1
            if not count:
                raise ValueError("No frames in requested interval")
    finally:
        video.release()
    print(f"Saved {count} frames to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=float("inf"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render(resolve_drive(args.drive), load_model(args.model), args.start, args.end)
