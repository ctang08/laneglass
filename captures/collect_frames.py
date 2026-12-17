"""Collect unannotated camera frames as JPEGs, grouped by drive."""

import argparse
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2

RESERVE_BYTES = 512 * 1024**2


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def collect(camera, folder, interval, duration):
    start = time.monotonic()
    next_sample = start
    count = 0
    try:
        while time.monotonic() - start < duration:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Camera feed stopped. Check the connection and camera index.")
            now = time.monotonic()
            if now - start >= duration:
                break
            if now < next_sample:
                continue
            path = folder / f"{count:06d}_{timestamp()}.jpg"
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise SystemExit("Could not encode camera frame.")
            if shutil.disk_usage(folder).free < RESERVE_BYTES + encoded.nbytes:
                raise SystemExit("Stopping to keep 512 MiB of disk space free.")
            # Publish only complete JPEGs, even when capture is interrupted.
            temporary = path.with_suffix(".part")
            try:
                temporary.write_bytes(memoryview(encoded))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            count += 1
            if count == 1:
                print(f"First frame saved ({frame.shape[1]} x {frame.shape[0]}).", flush=True)
            next_sample = now + interval
    finally:
        print(f"Saved {count} frames in {folder.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: %(default)s)")
    parser.add_argument(
        "--interval", type=float, default=2.0, help="seconds between frames (default: 2)"
    )
    parser.add_argument(
        "--duration", type=int, default=600, help="seconds to collect (default: 600)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "frames",
        help="parent folder for drives",
    )
    args = parser.parse_args()
    if (
        not math.isfinite(args.interval)
        or args.interval <= 0
        or args.duration < 1
        or args.camera < 0
    ):
        parser.error("Use positive interval and duration values and a nonnegative camera index.")

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    try:
        if not camera.isOpened():
            raise SystemExit(
                "Could not open camera. Check camera permission or try another --camera index."
            )
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        folder = args.output / f"drive_{timestamp()}_{uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        print(f"Collecting in {folder.resolve()}. Press Ctrl+C to stop.", flush=True)
        collect(camera, folder, args.interval, args.duration)
    except KeyboardInterrupt:
        pass
    except (OSError, cv2.error) as error:
        raise SystemExit(f"Capture failed: {error}") from error
    finally:
        camera.release()


if __name__ == "__main__":
    main()
