"""Draw a simulated continue-straight cue on existing prediction contact sheets."""

import cv2
import numpy as np

from drive_paths import CAPTURES, PREDICTIONS
from navigation import draw_navigation

TILE = (384, 216)  # score_drives.py contact sheet layout


def render(preview):
    sheet = cv2.imread(str(preview))
    frames = sorted((CAPTURES / "frames" / preview.parent.name).glob("*.jpg"))
    shown = 0
    indices = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
    for i, index in enumerate(indices):
        name = frames[index].with_suffix(".png").name
        masks = [
            cv2.resize(
                cv2.imread(str(preview.parent / kind / name), 0),
                TILE,
                interpolation=cv2.INTER_NEAREST,
            )
            for kind in ("road", "lanes")
        ]
        col, row = (i % 3) * TILE[0], (i // 3) * TILE[1]
        tile = sheet[row : row + TILE[1], col : col + TILE[0]]
        shown += draw_navigation(tile, *masks)
    output = preview.with_name("preview_navigation.jpg")
    if not cv2.imwrite(str(output), sheet):
        raise OSError(output)
    print(f"{output}: {shown}/{len(indices)} strips")


if __name__ == "__main__":
    for preview in sorted(PREDICTIONS.glob("*/preview.jpg")):
        render(preview)
