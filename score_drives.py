"""Generate pretrained YOLOP masks and score any matching binary reference masks."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from live_lanes import predict_masks, overlay_masks


ROOT = Path(__file__).resolve().parent


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def score_drive(session, drive):
    images = sorted(drive.glob("*.jpg"))
    if not images:
        return
    output = ROOT / "predictions" / drive.name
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
            reference = ROOT / "labels" / drive.name / name / filename
            if reference.exists():
                label = cv2.imread(str(reference), cv2.IMREAD_UNCHANGED)
                if label is None or label.shape != mask.shape or not np.isin(label, [0, 1, 255]).all():
                    raise ValueError(f"Expected a same-size binary grayscale PNG: {reference}")
                truth = label != 0
                totals[name][0] += np.count_nonzero(truth & (mask != 0))
                totals[name][1] += np.count_nonzero(truth | (mask != 0))
                totals[name][2] += 1
        if index in samples:
            tile = cv2.resize(overlay_masks(frame, masks), (384, 216))
            cv2.putText(tile, path.stem.split('_')[0], (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)
            tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    save(output / "preview.jpg", sheet)
    print(f"{drive.name}: predicted {len(images)} frames", flush=True)
    for name, (intersection, union, count) in totals.items():
        score = f"{intersection / union:.3f}" if union else "unavailable"
        print(f"  {name}: foreground IoU {score} ({count} labeled frames)", flush=True)


if __name__ == "__main__":
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    model = str(ROOT / "yolop-640-640.onnx")
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    for drive in sorted((ROOT / "captures").glob("drive_*")):
        score_drive(session, drive)
