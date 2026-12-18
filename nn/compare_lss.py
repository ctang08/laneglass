"""Compare LSS and plane projection with the same offline calibration."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from drive_paths import PREDICTIONS, drive_id, resolve_drive

from .ipm import GroundGrid
from .ipm_calibration import Motion, direction
from .lift_splat import VehicleLSS, ipm_features, probe
from .preview_ipm import calibrated_cameras, comparison
from .validate_ipm import ground_points, to_start


def vehicle_map(probability):
    """Common fixed 0–1 colour scale for both decoder outputs."""
    pixels = np.rint(probability.numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(pixels, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2BGRA)


def export_view(folder, frame, index, pose, lens, model, probability, features):
    args = frame.shape, pose, lens
    ipm = model.decode(ipm_features(*args, features))
    lss = model.decode(model.lift(*args, probability, features))
    panel = comparison(
        frame,
        vehicle_map(lss),
        GroundGrid(pixels_per_m=2),
        f"Frame {index}   /   vehicle probability   0 dark - 1 bright",
        vehicle_map(ipm),
        "LSS + vehicle head",
        "IPM + vehicle head",
    )
    name = folder / f"frame_{index:06d}"
    if not cv2.imwrite(str(name.with_suffix(".jpg")), panel):
        raise OSError(f"Could not save {name}")
    np.savez(
        name.with_suffix(".npz"),
        ipm=ipm.numpy(),
        lss=lss.numpy(),
        probability=probability.numpy(),
        depths=model.depths.numpy(),
    )


def marks_by_frame(path):
    marks = defaultdict(list)
    if path is not None:
        with path.open(newline="") as stream:
            for n, row in enumerate(csv.DictReader(stream)):
                start, end = int(row["start"]), int(row["end"])
                if not 0 <= start < end:
                    raise ValueError("Each mark needs 0 <= start < end")
                for k, i in enumerate((start, end)):
                    marks[i].append((n, float(row[f"u{k}"]), float(row[f"v{k}"])))
        if not marks:
            raise ValueError("No marks in CSV")
    return marks


def measure(rows, motion):
    """Compare corresponding marks without using the recording's automatic tracks."""
    for key in sorted(rows):
        (i, a, sa), (j, b, sb) = rows[key]
        rotation = motion.rotation[j] - motion.rotation[i]
        pitch, roll = motion.gravity[i : j + 1].mean(axis=0)
        yaw = rotation @ direction(pitch, roll, 0)[1]
        travel = motion.distance[j] - motion.distance[i]
        drift = np.linalg.norm(to_start(b, travel, yaw) - a, axis=-1)
        valid = np.isfinite(a + b).all()
        inside = all(((abs(p[:, 0]) < 10) & (p[:, 1] > 0) & (p[:, 1] < 25)).all() for p in (a, b))
        yield dict(
            start=i,
            end=j,
            reliable=bool(motion.reliable[i : j + 1].all()),
            covered=bool(valid),
            both_in_grid=inside,
            travel_m=travel,
            ipm_m=drift[0],
            lss_m=drift[1] if valid else None,
            start_sd_m=sa if np.isfinite(sa) else None,
            end_sd_m=sb if np.isfinite(sb) else None,
        )


def compare(drive, model, frames, marks):
    folder = PREDICTIONS / "lss_comparison" / drive_id(drive)
    folder.mkdir(parents=True, exist_ok=True)
    observations = defaultdict(list)
    video = cv2.VideoCapture(str(drive / "video.mp4"))
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        shape = tuple(
            int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        indices = sorted(set(frames) | set(marks))
        if not indices or min(indices) < 0 or max(indices) >= count:
            raise ValueError("Requested frame outside the recording or video unavailable")
        for i, _, pose, _, lens, _ in calibrated_cameras(drive, indices, shape):
            if not video.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise ValueError(f"Cannot seek to frame {i}")
            ok, frame = video.read()
            if not ok or frame.shape[:2] != shape:
                raise ValueError(f"Cannot decode frame {i}")
            probability, features = model.encode(frame)
            if i in frames:
                export_view(folder, frame, i, pose, lens, model, probability, features)
            if i in marks:
                pixels = np.array([row[1:] for row in marks[i]])
                if not ((pixels >= 0) & (pixels < shape[::-1])).all():
                    raise ValueError(f"Mark outside frame {i}")
                ipm = ground_points(pixels, pose, shape, lens)
                lss, sd = probe(pixels, pose, shape, lens, probability, model.depths)
                for (key, *_), a, b, s in zip(marks[i], ipm, lss, sd, strict=True):
                    observations[key].append((i, np.stack([a, b]), s))
    finally:
        video.release()
    if observations:
        rows = list(measure(observations, Motion.load(drive)))
        with (folder / "marks.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        paired = [[r["ipm_m"], r["lss_m"]] for r in rows if r["covered"] and r["reliable"]]
        print(f"{len(paired)}/{len(rows)} marks covered with reliable motion")
        if paired:
            ipm, lss = np.median(paired, axis=0)
            print(f"Median drift   IPM {ipm:.3f} m   LSS mean depth {lss:.3f} m")
    print(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", help="calibrated phone recording")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="original LSS vehicle weights"
    )
    parser.add_argument("--frames", nargs="+", type=int, default=[], help="export vehicle scores")
    parser.add_argument(
        "--marks", type=Path, help="CSV of start,end,u0,v0,u1,v1 in original pixels"
    )
    args = parser.parse_args()
    if not args.frames and not args.marks:
        parser.error("Supply --frames or --marks")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    compare(
        resolve_drive(args.drive),
        VehicleLSS(args.checkpoint),
        args.frames,
        marks_by_frame(args.marks),
    )


if __name__ == "__main__":
    main()
