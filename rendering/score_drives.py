"""Generate pretrained YOLOP masks and score any matching binary reference masks."""

import cv2
import numpy as np

from drive_paths import CAPTURES, PREDICTIONS
from live_lanes import overlay_masks
from yolop import create_session, predict_masks


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def score_drive(session, drive):
    images = sorted(drive.glob("*.jpg"))
    if not images:
        return
    output = PREDICTIONS / drive.name
    classes = ("road", "lanes")
    for name in classes:
        (output / name).mkdir(parents=True, exist_ok=True)
    # Accumulate foreground intersection and union separately for each task.
    totals = {name: [0, 0, 0] for name in classes}
    samples = set(np.linspace(0, len(images) - 1, min(12, len(images)), dtype=int))
    tiles = []
    for index, path in enumerate(images):
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Unreadable frame: {path}")
        masks = predict_masks(session, frame)
        for name, mask in zip(classes, masks):
            filename = path.with_suffix(".png").name
            save(output / name / filename, mask * 255)
            reference = CAPTURES / "labels" / drive.name / name / filename
            if reference.exists():
                label = cv2.imread(str(reference), cv2.IMREAD_UNCHANGED)
                if (
                    label is None
                    or label.shape != mask.shape
                    or not np.isin(label, [0, 1, 255]).all()
                ):
                    raise ValueError(f"Expected a same-size binary grayscale PNG: {reference}")
                truth = label != 0
                totals[name][0] += np.count_nonzero(truth & (mask != 0))
                totals[name][1] += np.count_nonzero(truth | (mask != 0))
                totals[name][2] += 1
        if index in samples:
            tile = cv2.resize(overlay_masks(frame, masks), (384, 216))
            cv2.putText(
                tile,
                path.stem.split("_")[0],
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
    save(output / "preview.jpg", sheet)
    print(f"{drive.name}: predicted {len(images)} frames", flush=True)
    for name, (intersection, union, count) in totals.items():
        score = f"{intersection / union:.3f}" if union else "unavailable"
        print(f"  {name}: foreground IoU {score} ({count} labeled frames)", flush=True)


if __name__ == "__main__":
    session = create_session(threads=4)
    for drive in sorted((CAPTURES / "frames").glob("drive_*")):
        score_drive(session, drive)
