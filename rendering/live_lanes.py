"""Preview a forward-facing camera using the pretrained HUST YOLOP model."""

import argparse

import cv2

from navigation import draw_navigation
from yolop import create_session, predict_masks


def overlay_masks(frame, masks):
    tinted = frame.copy()
    for mask, color in zip(masks, [(40, 180, 50), (0, 255, 255)]):
        tinted[mask != 0] = color
    return cv2.addWeighted(tinted, 0.65, frame, 0.35, 0)


def overlay(session, frame):
    road, lanes = predict_masks(session, frame)
    preview = overlay_masks(frame, (road, lanes))
    draw_navigation(preview, road, lanes)
    return preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="macOS camera index")
    args = parser.parse_args()
    session = create_session()
    camera = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    title = "Lane markings and continue-straight path"
    try:
        if not camera.isOpened():
            raise SystemExit(
                "Check Camera permission for your terminal and try another --camera index."
            )
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Camera feed stopped. Check the USB connection and restart.")
            cv2.imshow(title, overlay(session, frame))
            if (
                cv2.waitKey(1) in (27, ord("q"))
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
