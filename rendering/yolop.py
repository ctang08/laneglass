"""Shared HUST YOLOP preprocessing, inference and mask extraction."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def weights_path():
    path = Path(__file__).resolve().with_name("yolop-640-640.onnx")
    if not path.is_file():
        raise FileNotFoundError(f"Place the YOLOP weights at {path}. See the setup in README.md.")
    return path


def create_session(*, threads=0):
    """Keep ONNX Runtime's default thread count unless a caller supplies a budget."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(weights_path()), options, providers=["CPUExecutionProvider"])


def prepare_frame(frame):
    height, width = frame.shape[:2]
    scale = min(640 / width, 640 / height)
    w, h = round(width * scale), round(height * scale)
    x, y = (640 - w) // 2, (640 - h) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[y : y + h, x : x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb -= (0.485, 0.456, 0.406)
    rgb /= (0.229, 0.224, 0.225)
    return {"images": rgb.transpose(2, 0, 1)[None]}, (x, y, w, h)


def segmentation_mask(scores, crop):
    """Return a binary foreground mask with the letterbox padding removed."""
    x, y, w, h = crop
    patch = scores[0, :, y : y + h, x : x + w]
    return (patch[1] > patch[0]).astype(np.uint8)


def predict_masks(session, frame):
    height, width = frame.shape[:2]
    inputs, crop = prepare_frame(frame)
    scores = session.run(["drive_area_seg", "lane_line_seg"], inputs)
    return [
        cv2.resize(segmentation_mask(layer, crop), (width, height), interpolation=cv2.INTER_NEAREST)
        for layer in scores
    ]
