"""Measure how well static pavement aligns between offline IPM frames."""

import argparse
import json

import cv2
import numpy as np

from drive_paths import PREDICTIONS, drive_id, replay_drives

from .calibrate_ipm import calibration_pairs, pair_tracks
from .ipm import GroundGrid, lens_parameters
from .ipm_calibration import Motion, direction, rays
from .preview_ipm import calibrated_cameras
from .ribbon_vision import STRIDE


def validation_pairs(motion, limit):
    """Exclude whole calibration windows, including failed attempts and checks."""
    reserved = {i for i, *_ in calibration_pairs(motion)}
    pairs = []
    for i in range(0, len(motion.time) - 1, STRIDE):
        if i in reserved:
            continue
        segment = motion.distance[i + 1 : i + STRIDE] - motion.distance[i]
        j = i + 1 + int(np.argmin(abs(segment - 2)))
        travel = motion.distance[j] - motion.distance[i]
        if not motion.reliable[i : j + 1].all() or not 1 <= travel <= 2.75:
            continue
        if motion.time[j] - motion.time[i] <= 0.35:
            pairs.append((i, j, travel, motion.rotation[j] - motion.rotation[i]))
    return [pairs[k] for k in np.linspace(0, len(pairs) - 1, min(len(pairs), limit), dtype=int)]


def ground_points(pixels, camera, shape, lens):
    """Intersect image rays with the road in (right, forward) metres below the lens."""
    sight = rays(pixels, lens_parameters(camera, shape, lens))
    forward, down = direction(
        *np.radians([camera.pitch_up_deg, camera.roll_deg, camera.yaw_left_deg])
    )
    scale = sight @ down
    depth = camera.height_m / np.where(scale > 0, scale, np.nan)
    right = np.cross(down, forward)
    return np.column_stack((sight @ right, sight @ forward)) * depth[:, None]


def to_start(points, travel, yaw):
    """Move second-view points into the first frame along a constant-curvature arc."""
    c, s = np.cos(yaw), np.sin(yaw)
    chord = travel * np.sinc(yaw / (2 * np.pi))
    offset = chord * np.array([np.sin(yaw / 2), np.cos(yaw / 2)])
    return points @ np.array([[c, -s], [s, c]]) + offset


def score_pair(matches, first, second, shape, travel, yaw, rotation, grid=GroundGrid()):
    """Compare both models on the same road tracks, without fitting a road plane."""
    if matches is None:
        return {}
    a, b, road = matches
    a, b = a[road], b[road]
    views, bearings = [], []
    for pixels, (original, filtered, lens) in [(a, first), (b, second)]:
        views.append([ground_points(pixels, cam, shape, lens) for cam in (original, filtered)])
        bearings.append(rays(pixels, lens_parameters(original, shape, lens)))
    # Shape: exposure x camera model x track x (right, forward).
    xy = np.asarray(views)
    right, forward = xy[..., 0], xy[..., 1]
    inside = (abs(right) < grid.width_m / 2) & (forward > 0) & (forward < grid.forward_m)
    raw = inside.all(axis=(0, 1))
    # Suppress hood, shadow and ambiguous paint tracks that barely move down
    # after gyro compensation. Use only the shared lens and motion for this cut.
    end = bearings[1] @ cv2.Rodrigues(rotation)[0].T
    flow = end[:, :2] / end[:, 2:] - bearings[0][:, :2]
    common = raw & (np.maximum(a[:, 1], b[:, 1]) < 0.8 * shape[0])
    common &= (flow[:, 1] > 0.004) & (np.linalg.norm(flow, axis=1) > 0.008)
    delta = to_start(xy[1], travel, yaw) - xy[0]
    distance = np.linalg.norm(delta, axis=-1)
    # A shared, estimated range keeps each correspondence in the same bin.
    ahead = forward[0].mean(axis=0)
    result = {}
    for name, mask in [
        ("raw", raw),
        ("all", common),
        ("near", common & (ahead < 10)),
        ("middle", common & (ahead >= 10) & (ahead < 15)),
        ("far", common & (ahead >= 15)),
    ]:
        if mask.sum() < 5:
            continue
        stats = dict(
            tracks=int(mask.sum()),
            shift_px=float(np.median(np.linalg.norm(b[mask] - a[mask], axis=1))),
        )
        for k, model in enumerate(("original", "kalman")):
            lateral, longitudinal = np.median(abs(delta[k, mask]), axis=0)
            stats[model] = dict(
                drift_m=float(np.median(distance[k, mask])),
                lateral_m=float(lateral),
                forward_m=float(longitudinal),
                # Positive when the point came closer by less than expected.
                signed_forward_m=float(np.median(delta[k, mask, 1])),
            )
        result[name] = stats
    return result


def validate(drive, limit):
    motion = Motion.load(drive)
    pairs = validation_pairs(motion, limit)
    video = cv2.VideoCapture(str(drive / "video.mp4"))
    try:
        if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(motion.time):
            raise ValueError("Cannot open video or video length and timestamps disagree")
        shape = tuple(
            int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        indices = [n for i, j, *_ in pairs for n in (i, j)]
        poses = {}
        # Still verify the saved calibration and report its status for stationary clips.
        cameras = calibrated_cameras(drive, indices or [0], shape)
        for i, _, filtered, source, lens, original in cameras:
            poses[i] = original, filtered, lens
        rows = []
        if pairs:
            for i, j, travel, angle, matches in pair_tracks(drive, motion, video, pairs):
                pitch, roll = motion.gravity[i : j + 1].mean(axis=0)
                yaw = angle @ direction(pitch, roll, 0)[1]
                rate = np.degrees(yaw) / (motion.time[j] - motion.time[i])
                scores = score_pair(matches, poses[i], poses[j], shape, travel, yaw, angle)
                rows.append(dict(start=i, end=j, travel_m=travel, yaw_deg_s=rate, scores=scores))
    finally:
        video.release()
    result = dict(
        drive=drive_id(drive),
        status=source.removeprefix("kalman_"),
        lens_frames=sum(poses[i][2] is not None for i in indices),
        pairs=rows,
    )
    folder = PREDICTIONS / "ipm_validation"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (drive_id(drive) + ".json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def report(label, rows, band="all"):
    selected = [r for r in rows if band in r["scores"]]
    scores = [r["scores"][band] for r in selected]
    print(f"{label}   {len(scores)}/{len(rows)} pairs", end="")
    if scores:
        values = np.array([[s[k]["drift_m"] for k in ("original", "kalman")] for s in scores])
        old, new = np.median(values, axis=0)
        lateral = np.median(
            [[s[k]["lateral_m"] for k in ("original", "kalman")] for s in scores], axis=0
        )
        wins = (values[:, 1] < values[:, 0]).sum()
        print(
            f"   median drift {old:.3f} → {new:.3f} m   lower on {wins}"
            f"   lateral {lateral[0]:.3f} → {lateral[1]:.3f} m",
            end="",
        )
        if band in ("near", "middle", "far"):
            bias = np.median(
                [[s[k]["signed_forward_m"] for k in ("original", "kalman")] for s in scores],
                axis=0,
            )
            travel = np.median([r["travel_m"] for r in selected])
            shift = np.median([s["shift_px"] for s in scores])
            print(
                f"\n   signed forward {bias[0]:+.3f} → {bias[1]:+.3f} m"
                f"   travel {travel:.3f} m   track shift {shift:.1f} px",
                end="",
            )
    print(flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", nargs="?", help="phone recording, defaults to latest")
    parser.add_argument("--all", action="store_true", help="check all phone recordings")
    parser.add_argument("--max-pairs", type=int, default=120, help="per drive (default 120)")
    args = parser.parse_args()
    if args.max_pairs < 1 or (args.drive and args.all):
        parser.error("Specify one drive or --all and a positive --max-pairs")
    drives = replay_drives(args.drive, all_drives=args.all)
    if not drives:
        parser.error("No phone recordings")
    cv2.setNumThreads(2)
    rows = []
    for drive in drives:
        try:
            result = validate(drive, args.max_pairs)
        except (OSError, ValueError) as exc:
            if not args.all:
                parser.error(str(exc))
            print(f"Skipping {drive.name} ({exc})", flush=True)
            continue
        report(f"{drive.name} ({result['status']})", result["pairs"])
        rows.extend(result["pairs"])
    report("Before flow and hood cuts", rows, "raw")
    if not any("all" in r["scores"] for r in rows):
        parser.error("No scorable pairs outside calibration windows")
    report("Overall", rows)
    report("Low yaw", [r for r in rows if abs(r["yaw_deg_s"]) <= 3.5])
    report("Turning", [r for r in rows if abs(r["yaw_deg_s"]) > 3.5])
    for name, band in [("Under 10 m", "near"), ("10–15 m", "middle"), ("15–25 m", "far")]:
        report(name, rows, band)
    print(PREDICTIONS / "ipm_validation")


if __name__ == "__main__":
    main()
