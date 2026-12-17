"""Per-frame inputs from raw video and the existing frozen YOLOP network."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from drive_paths import DRIVES, PREDICTIONS
from yolop import create_session, prepare_frame, segmentation_mask, weights_path

STRIDE = 12


def detector():
    return create_session(threads=5)


def vehicles(predictions, crop):
    """Convert YOLOP's one-class predictions to an occlusion mask."""
    x, y, w, h = crop
    result = np.zeros((h, w), np.uint8)
    scores = predictions[:, 4] * predictions[:, 5]
    det = predictions[scores > 0.45]
    if not len(det):
        return result
    boxes = det[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2 + [x, y]
    boxes = np.rint(boxes).astype(int)
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores[scores > 0.45].tolist(), 0.45, 0.45)
    for i in np.asarray(keep).ravel():
        u, v, bw, bh = boxes[i]
        cv2.rectangle(result, (u - 2, v - 2), (u + bw + 2, v + bh + 2), 255, -1)
    return result


def extract(session, frame):
    inputs, crop = prepare_frame(frame)
    detection, road, lane = session.run(["det_out", "drive_area_seg", "lane_line_seg"], inputs)
    car = vehicles(detection[0], crop)
    layers = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)]
    for scores in (road, lane):
        layers.append(segmentation_mask(scores, crop) * 255)
    layers.append(car)
    vision = np.stack([cv2.resize(a, (96, 54), interpolation=cv2.INTER_AREA) for a in layers])
    occluded = cv2.resize(car, (320, 180), interpolation=cv2.INTER_NEAREST)
    return vision, occluded


def cache_path(drive):
    video = drive / "video.mp4"
    key = f"vision-v1-{video.stat().st_mtime_ns}-{weights_path().stat().st_mtime_ns}-{STRIDE}"
    return PREDICTIONS / drive.name / (key + ".npz")


def cache(drive, session):
    target = cache_path(drive)
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    reader = cv2.VideoCapture(str(drive / "video.mp4"))
    images, masks = [], []
    try:
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise ValueError(f"Cannot open {drive}")
        for i in range(count):
            if not reader.grab():
                raise ValueError(f"Missing frame {i}")
            if i % STRIDE:
                continue
            ok, frame = reader.retrieve()
            if not ok:
                raise ValueError(f"Unreadable frame {i}")
            image, mask = extract(session, frame)
            images.append(image)
            masks.append(np.packbits(mask, axis=1))
            if i % (STRIDE * 100) == 0:
                print(drive.name, i, "/", count, flush=True)
    finally:
        reader.release()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        np.savez_compressed(path, images=images, masks=masks)
        path.replace(target)
    print(f"Cached {target}", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    model = detector()
    for folder in sorted(DRIVES.glob("drive_*")):
        if (folder / "imu.csv").exists():
            cache(folder, model)
