"""Estimate an offline phone mount and per-frame tilt from GPS, IMU and video."""

import argparse
import csv
import json
from dataclasses import asdict, replace

import cv2
import numpy as np

from drive_paths import PREDICTIONS, drive_id, replay_drives
from replay_navigation import Camera

from .ipm import lens_parameters
from .ipm_calibration import Motion, estimate_mount, filter_tilt, observe, tracks
from .preview_ipm import frame_cameras
from .ribbon_vision import STRIDE, cache_path, detector, extract


def calibration_pairs(motion):
    """Spread up to 300 candidate pairs over the recording before inspecting video."""
    pairs = list(motion.pairs(STRIDE))
    return [pairs[i] for i in np.linspace(0, len(pairs) - 1, min(300, len(pairs)), dtype=int)]


def pair_tracks(drive, motion, video, pairs):
    """Decode ordered, disjoint pairs starting on vision cache boundaries."""
    path = cache_path(drive)
    session, masks = None, None
    if path.exists():
        with np.load(path) as cache:
            masks = cache["images"][:, 1:]
        if len(masks) != len(range(0, len(motion.time), STRIDE)):
            raise ValueError("Vision cache and video disagree")
    else:
        session = detector()

    prev = -1
    for i, j, travel, angle in pairs:
        frames = []
        for n in (i, j):
            if n - prev > 60:
                if not video.set(cv2.CAP_PROP_POS_FRAMES, n):
                    raise ValueError(f"Cannot seek to frame {n}")
            else:
                for _ in range(prev + 1, n):
                    if not video.grab():
                        raise ValueError(f"Cannot advance to frame {n}")
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {n}")
            frames.append(frame)
            prev = n
        layers = masks[i // STRIDE] if masks is not None else extract(session, frames[0])[0][1:]
        yield i, j, travel, angle, tracks(*frames, layers)


def observations(drive, motion, video, shape, camera):
    pairs = calibration_pairs(motion)
    if not pairs:
        return {}, {}, 0
    indices = sorted({i for a, b, _, _ in pairs for i in (a, b)})
    lenses = {}
    logged = 0
    for i, _, _, _, lens in frame_cameras(drive, indices, shape):
        if lens is not None:
            logged += 1
        lenses[i] = lens_parameters(camera, shape, lens)
    train, held = {}, {}
    for i, j, travel, angle, matches in pair_tracks(drive, motion, video, pairs):
        obs = observe(matches, lenses[i], lenses[j], angle, travel, motion.gravity[i])
        if obs is not None:
            # Reserve every fifth usable, non-overlapping pair before fitting.
            dest = held if (len(train) + len(held)) % 5 == 4 else train
            dest[i] = obs
    return train, held, logged


def calibrate(drive):
    setup = drive / "camera.json"
    info = json.loads(setup.read_text()) if setup.exists() else {}
    camera = Camera(**info.get("mount", {}))
    video = cv2.VideoCapture(str(drive / "video.mp4"))
    try:
        if not video.isOpened():
            raise ValueError("Cannot open video.mp4. The recording may still be in progress.")
        motion = Motion.load(drive)
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(motion.time):
            raise ValueError("Video length and timestamps disagree")
        shape = tuple(
            int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        train, held, logged = observations(drive, motion, video, shape, camera)
    finally:
        video.release()
    mount, accepted = estimate_mount(camera, motion, train)
    tilt = filter_tilt(motion, mount, bool(accepted))
    scores = []
    for i, _, pose, _, _ in frame_cameras(drive, list(held), shape):
        updated = replace(mount, pitch_up_deg=tilt[i, 0], roll_deg=tilt[i, 1])
        scores.append(
            dict(
                frame=i,
                tracks=len(held[i].start),
                baseline_px=held[i].error_px(pose),
                filtered_px=held[i].error_px(updated),
            )
        )
    status = "tilt_only" if not accepted else "limited" if len(accepted) < 10 else "fitted"
    result = dict(
        drive=drive_id(drive),
        shape=shape,
        frames=len(tilt),
        gps_lag_s=motion.delay,
        status=status,
        mount=asdict(mount),
        logged_lens_frames=logged,
        fit_candidates=len(train),
        accepted=len(accepted),
        held_out=scores,
    )
    if scores:
        result["median_px"] = {
            key: float(np.median([s[key] for s in scores]))
            for key in ("baseline_px", "filtered_px")
        }
    folder = PREDICTIONS / "ipm_calibration" / drive_id(drive)
    folder.mkdir(parents=True, exist_ok=True)
    used = set(accepted)
    with (folder / "poses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "seconds", "pitch_up_deg", "roll_deg", "speed_m_s", "pair"])
        for i, (p, r) in enumerate(tilt):
            role = (
                "fit" if i in used else "check" if i in held else "rejected" if i in train else ""
            )
            writer.writerow([i, motion.time[i], p, r, motion.speed[i], role])
    (folder / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"{drive.name}   {result['status']}   {len(accepted)} fit pairs   "
        f"{len(scores)} checks   {logged} frames with lens metadata",
        flush=True,
    )
    if accepted:
        print(
            f"  Height {mount.height_m:.2f} m, yaw {mount.yaw_left_deg:+.2f}° left, "
            f"pitch {mount.pitch_up_deg:+.2f}° up, roll {mount.roll_deg:+.2f}°"
        )
    else:
        print("  Insufficient motion or visual evidence. Keeping the original height and yaw.")
    if scores:
        med = result["median_px"]
        print(
            f"  Median road reprojection error {med['baseline_px']:.2f} → {med['filtered_px']:.2f} px"
        )
    print(folder / "calibration.json", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", nargs="?", help="drive name, defaults to latest")
    parser.add_argument("--all", action="store_true", help="process all phone drives separately")
    args = parser.parse_args()
    if args.drive and args.all:
        parser.error("Specify one drive or --all")
    drives = replay_drives(args.drive, all_drives=args.all)
    if not drives:
        parser.error("No phone recordings")
    cv2.setNumThreads(2)
    completed = 0
    for drive in drives:
        try:
            calibrate(drive)
        except (ValueError, OSError) as exc:
            if not args.all:
                parser.error(str(exc))
            print(f"Skipping {drive.name} ({exc})", flush=True)
        else:
            completed += 1
    if not completed:
        parser.error("No usable recordings")


if __name__ == "__main__":
    main()
