"""Preview a forward-facing camera using the pretrained HUST YOLOP model."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def predict_masks(session, frame):
    height, width = frame.shape[:2]
    scale = min(640 / width, 640 / height)
    w, h = round(width * scale), round(height * scale)
    x, y = (640 - w) // 2, (640 - h) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[y:y+h, x:x+w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb -= (0.485, 0.456, 0.406)
    rgb /= (0.229, 0.224, 0.225)
    road, lanes = session.run(["drive_area_seg", "lane_line_seg"],
                              {"images": rgb.transpose(2, 0, 1)[None]})
    masks = []
    for scores in (road, lanes):
        crop = scores[0, :, y:y+h, x:x+w]
        mask = (crop[1] > crop[0]).astype(np.uint8)
        masks.append(cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST))
    return masks


def overlay_masks(frame, masks):
    tinted = frame.copy()
    for mask, color in zip(masks, [(40, 180, 50), (0, 255, 255)]):
        tinted[mask != 0] = color
    return cv2.addWeighted(tinted, 0.65, frame, 0.35, 0)


def overlay(session, frame):
    return overlay_masks(frame, predict_masks(session, frame))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="macOS camera index")
    args = parser.parse_args()
    model = Path(__file__).with_name("yolop-640-640.onnx")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    camera = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    title = "Lane markings and road area"
    try:
        if not camera.isOpened():
            raise SystemExit("Check Camera permission for your terminal and try another --camera index.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Camera feed stopped. Check the USB connection and restart.")
            cv2.imshow(title, overlay(session, frame))
            if cv2.waitKey(1) in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
