"""Replay CondLaneNet and the original stripe fitter on unmodified phone video."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from drive_paths import resolve_drive
from lane_alignment import FAR, HEIGHT, NEAR, WIDTH
from lane_guidance import paint_evidence
from .condlanenet import CondLaneNet


def infer(drive, model, output, batch_size):
    with (drive / "timestamps.csv").open(newline="") as stream:
        stamps = list(csv.DictReader(stream))
    uptime = np.array([int(s["uptime_ns"]) for s in stamps], dtype=np.int64)
    if not len(stamps) or (np.diff(uptime) <= 0).any():
        raise ValueError("Expect increasing phone times")
    seconds = (uptime - uptime[0]) / 1e9
    reader = cv2.VideoCapture(str(drive / "video.mp4"))
    start = time.monotonic()
    try:
        with output.open("x") as stream:
            for begin in range(0, len(stamps), batch_size):
                frames = []
                for i in range(begin, min(begin + batch_size, len(stamps))):
                    ok, frame = reader.read()
                    if not ok or int(stamps[i]["frame"]) != i:
                        raise ValueError(f"Missing or unaligned frame {i}")
                    frames.append(frame)
                results = model.predict(frames)
                for i, (frame, lanes) in enumerate(zip(frames, results, strict=True), begin):
                    h, w = frame.shape[:2]
                    paint = paint_evidence(frame)
                    row = dict(
                        frame=i,
                        seconds=seconds[i],
                        width=w,
                        height=h,
                        paint=[paint["left"], paint["right"]] if paint else None,
                        lines=[
                            dict(
                                score=score, xy=(points * [WIDTH / w, HEIGHT / h]).round(4).tolist()
                            )
                            for score, points in lanes
                        ],
                    )
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                if (i + 1) % 200 == 0 or i + 1 == len(stamps):
                    print(
                        f"{output.stem}: {i+1}/{len(stamps)}, {time.monotonic()-start:.1f}s",
                        flush=True,
                    )
            if reader.grab():
                raise ValueError("Video extends past timestamps")
    finally:
        reader.release()


def pair(lines):
    """Require two curves spanning the same sampling rows as the original fitter.

    Use the nearest boundaries on opposite sides at the near row. Do not reach
    past an implausible boundary to the next lane over to manufacture a pair.
    """
    samples = {}
    for idx, line in enumerate(lines):
        xy = np.asarray(line["xy"])
        if xy[0, 1] <= FAR and xy[-1, 1] >= NEAR:
            far, near = np.interp([FAR, NEAR], xy[:, 1], xy[:, 0])
            if min(far, near) >= 0 and max(far, near) < WIDTH:
                samples[idx] = np.array([far, near])
    mid = WIDTH / 2
    left = max(
        (i for i, (_, x) in samples.items() if x < mid), key=lambda i: samples[i][1], default=None
    )
    right = min(
        (i for i, (_, x) in samples.items() if x >= mid), key=lambda i: samples[i][1], default=None
    )
    if left is None or right is None:
        return None, "no bracket"
    a, b = samples[left], samples[right]
    # Mirror lane_alignment.lane_pair(dashes=True) on the two sampled points.
    if mid - a[1] < 25 or b[1] - mid < 25:
        return None, "near center"
    slopes = (a[0] - a[1]) / (NEAR - FAR), (b[1] - b[0]) / (NEAR - FAR)
    if not all(0.45 < s < 2.4 for s in slopes):
        return None, "slope"
    far_width, near_width = b - a
    if not 175 < near_width < 435 or not 10 < far_width < 0.65 * near_width:
        return None, "width"
    if not 1.65 < (near_width - far_width) / (NEAR - FAR) < 3.85:
        return None, "convergence"
    if np.any(np.abs((a + b) / 2 - mid) > [100, 120]):
        return None, "midpoint"
    return (left, right), "pair"


def measurements(row):
    indices, reason = pair(row["lines"])
    result = dict(
        frame=row["frame"],
        seconds=row["seconds"],
        paint_pair=int(row["paint"] is not None),
        cond_lines=len(row["lines"]),
        cond_pair=int(indices is not None),
        cond_status=reason,
    )
    for side, idx in zip(("left", "right"), indices or (None, None)):
        far = near = None
        if idx is not None:
            x, y = np.asarray(row["lines"][idx]["xy"]).T
            far, near = np.interp([FAR, NEAR], y, x).round(3)
        result[f"cond_{side}_far"] = far
        result[f"cond_{side}_near"] = near
    return result


def comparison(frame, row):
    """Draw all predictions. Only paired boundaries get the bright stroke and row dots."""
    base = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    canvas = np.full((HEIGHT + 80, 2 * WIDTH, 3), (29, 23, 18), np.uint8)
    mint, amber, white = (180, 245, 78), (45, 182, 255), (250, 246, 241)
    selected, status = pair(row["lines"])
    statuses = {
        "no bracket": "No pair at both rows",
        "width": "Width outside limits",
        "slope": "Slope outside limits",
        "convergence": "Convergence outside limits",
        "midpoint": "Center outside limits",
        "near center": "Boundary near center",
    }
    notes = ["Pair" if row["paint"] else "No pair", statuses.get(status, "Pair")]

    def text(label, x, y, color=white):
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)

    for n, name in enumerate(("Original paint detector", "CondLaneNet-L")):
        origin = n * WIDTH
        text(name, origin + 16, 26)
        text(notes[n], origin + 358, 26, mint if notes[n] == "Pair" else white)
        plane = canvas[40 : 40 + HEIGHT, origin : origin + WIDTH]
        plane[:] = base
        if n == 0:
            lines = [np.array([[a, FAR], [b, NEAR]]) for a, b in (row["paint"] or [])]
        else:
            lines = [np.asarray(line["xy"]) for line in row["lines"]]
        for idx, line in enumerate(lines):
            paired = n == 0 or idx in (selected or ())
            points = np.rint(line).astype(np.int32)
            color = mint if paired else amber
            cv2.polylines(plane, [points], False, (20, 20, 20), 3 if paired else 2, cv2.LINE_AA)
            cv2.polylines(plane, [points], False, color, 2 if paired else 1, cv2.LINE_AA)
            if paired:
                for y in (FAR, NEAR):
                    x = round(np.interp(y, line[:, 1], line[:, 0]))
                    cv2.circle(plane, (x, y), 4, (16, 16, 16), -1, cv2.LINE_AA)
                    cv2.circle(plane, (x, y), 3, mint, -1, cv2.LINE_AA)
    canvas[:, WIDTH - 1 : WIDTH + 1] = 45
    text(f"Frame {row['frame']}    /    {row['seconds']:.2f} s", 16, HEIGHT + 66)
    text("Pair candidate", WIDTH + 16, HEIGHT + 66, mint)
    text("Other curves", WIDTH + 197, HEIGHT + 66, amber)
    text(f"{len(row['lines'])} curves", WIDTH + 490, HEIGHT + 66)
    return canvas


def preview(drive, predictions, output):
    from replay_navigation import encoder

    reader = cv2.VideoCapture(str(drive / "video.mp4"))
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        with predictions.open() as rows, encoder(output, fps, (2 * WIDTH, HEIGHT + 80)) as writer:
            for i, line in enumerate(rows):
                ok, frame = reader.read()
                row = json.loads(line)
                if not ok or i != row["frame"] or frame.shape[:2] != (row["height"], row["width"]):
                    raise ValueError(f"Predictions and video differ at frame {i}")
                writer.write(comparison(frame, row).tobytes())
            if reader.grab():
                raise ValueError("Incomplete predictions")
    finally:
        reader.release()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory under predictions"
    )
    parser.add_argument("--device", default="cpu", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--video", action="store_true", help="Also encode a side-by-side MP4 with FFmpeg"
    )
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    drive = resolve_drive(args.drive)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = CondLaneNet.load(args.weights, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "predictions.jsonl"
    infer(drive, model, path, args.batch)
    with path.open() as src, (args.output / "coverage.csv").open("x", newline="") as dest:
        rows = [measurements(json.loads(line)) for line in src]
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.video:
        preview(drive, path, args.output / "comparison.mp4")
    for field in ("paint_pair", "cond_pair"):
        print(f"{field}: {sum(r[field] for r in rows)}/{len(rows)} frames")


if __name__ == "__main__":
    run()
