"""Render the two saved angle sequences on exactly the scored test views."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from drive_paths import resolve_drive
from replay_navigation import Camera, draw, encoder

from .ribbon_net import DISTANCES, apply_delta, camera_with_tilt, sample
from .ribbon_vision import STRIDE, cache_path
from .route_targets import timeline


def comparison_frame(raw, pose, path, progress, mask, seconds, row, arrays):
    """Use the same projection, masking and path horizon on both sides."""
    image = np.full((548, 1608, 3), (35, 26, 20), np.uint8)
    white, muted = (250, 246, 241), (208, 199, 181)

    def label(x, y, text, color=white, size=0.65, weight=1):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    valid = arrays["valid"][row] & (DISTANCES <= 45)
    for x, name, key in ((0, "RibbonNet", "ribbon"), (808, "LaneFuse", "fusion")):
        adjusted = apply_delta(path, arrays[key + "_delta"][row])
        xy = sample(adjusted)
        if not np.allclose(xy, arrays[key][row], atol=1e-5):
            raise ValueError("Replay geometry no longer matches the saved predictions")
        panel = raw.copy()
        draw(panel, pose, adjusted, progress, mask)
        image[46:496, x : x + 800] = cv2.resize(panel, (800, 450), interpolation=cv2.INTER_AREA)
        label(x + 16, 31, name, size=0.82, weight=2)
        if valid.any():
            error = np.linalg.norm((xy - arrays["target"][row])[valid], axis=1).mean()
            label(x + 515, 30, f"5-45 m error   {error:.3f} m", (255, 219, 155))
    label(16, 528, f"Test drive    {seconds:.1f} s     /     frame {arrays['frame'][row]}")
    label(528, 528, "Scored views only    /    error to reconstructed drive", muted, 0.60)
    label(1280, 528, "(c) OpenStreetMap contributors", muted, 0.55)
    return image


def preview(directory):
    report = json.loads((directory / "scores.json").read_text())
    drive = resolve_drive(report["test"])
    with np.load(directory / "predictions.npz") as archive:
        arrays = dict(archive)
    frames = arrays["frame"]
    with np.load(cache_path(drive)) as cached:
        masks = np.unpackbits(cached["masks"][frames // STRIDE], axis=2)
    reader = cv2.VideoCapture(str(drive / "video.mp4"))
    count = 0
    try:
        fps = reader.get(cv2.CAP_PROP_FPS) / STRIDE
        with encoder(directory / "comparison.mp4", fps, (1608, 548)) as stream:
            for i, t, nav in timeline(drive):
                if not reader.grab():
                    raise ValueError(f"Missing frame {i}")
                if i != frames[count]:
                    continue
                ok, raw = reader.retrieve()
                if not ok or abs(t - arrays["seconds"][count]) > 1e-5:
                    raise ValueError(f"Invalid or mistimed frame {i}")
                pose = camera_with_tilt(Camera(), nav.pitch())
                mask = 255 * (1 - cv2.dilate(masks[count], np.ones((3, 3), np.uint8)))
                image = comparison_frame(
                    raw, pose, nav.ahead(t), nav.progress, mask, t, count, arrays
                )
                stream.write(memoryview(image))
                if count == len(frames) // 2:
                    cv2.imwrite(str(directory / "midpoint.jpg"), image)
                count += 1
                if count == len(frames):
                    break
            if count != len(frames):
                raise ValueError("Incomplete test replay")
    finally:
        reader.release()
    print(f"Rendered {count} paired views at {fps:.2f} fps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    cv2.setNumThreads(1)
    preview(parser.parse_args().directory)
