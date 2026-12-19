"""Export experimental IPM images from a phone drive, without training or routing."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from drive_paths import PREDICTIONS, drive_id, replay_drives
from replay_navigation import Camera
from trajectory import read_columns

from .ipm import GroundGrid, IPMEncoder


def with_gravity(camera, imu, stamp):
    """Approximate tilt on level ground using only motion available at this frame."""
    uptime = int(stamp["uptime_ns"])
    lo, hi = np.searchsorted(imu[:, 0], [uptime - 1_500_000_000, uptime], side="right")
    window = imu[lo:hi]
    window = window[window[:, 1] <= int(stamp["elapsed_ns"])]
    if not len(window) or uptime - window[-1, 0] > 150_000_000:
        return camera
    x, y, z = window[:, 2:].mean(axis=0)
    if not 8 < np.linalg.norm([x, y, z]) < 11 or abs(x) < 7:
        return camera
    # Match the renderer's clockwise image roll. For these landscape recordings
    # gravity points along -X, and the opposite landscape orientation flips Y.
    pitch = np.degrees(np.arctan2(z, np.hypot(x, y)))
    roll = np.degrees(np.arctan2(-np.sign(x) * y, abs(x)))
    return replace(camera, pitch_up_deg=float(pitch), roll_deg=float(roll))


def frame_cameras(drive, indices, shape, mount=None):
    """Read the saved mount and frame-aligned lens values, including legacy drives."""
    setup = drive / "camera.json"
    info = json.loads(setup.read_text()) if setup.exists() else {}
    if info and (info["height"], info["width"]) != shape[:2]:
        raise ValueError("camera.json dimensions disagree with video.mp4")
    config = json.loads(mount.read_text()) if mount else info.get("mount", {})
    camera = Camera(**config)
    fixed = mount is not None or info.get("mount_source") == "user"
    imu = None
    if not fixed and (drive / "imu.csv").exists():
        imu = read_columns(
            drive / "imu.csv",
            ["uptime_ns", "elapsed_ns", "gravity_x_m_s2", "gravity_y_m_s2", "gravity_z_m_s2"],
        ).T
        if np.any(np.diff(imu[:, 0]) < 0):
            raise ValueError("IMU uptime must be ordered")

    with (drive / "timestamps.csv").open(newline="") as stream:
        stamps = list(csv.DictReader(stream))
    wanted = set(indices)
    for i in wanted:
        if not 0 <= i < len(stamps) or int(stamps[i]["frame"]) != i:
            raise ValueError(f"Missing timestamp for frame {i}")
    lenses = {}
    mounted = {}
    log = drive / "observations.jsonl"
    if log.exists() and mount is None:
        with log.open() as stream:
            for i, line in enumerate(stream):
                if i in wanted:
                    row = json.loads(line)
                    if any(row[k] != int(stamps[i][k]) for k in ("frame", "sequence", "uptime_ns")):
                        raise ValueError(f"Observation out of sync at frame {i}")
                    if row.get("lens"):
                        lenses[i] = row["lens"]["intrinsics_px"]
                        calibration = row.get("calibration", {})
                        if calibration.get("state") == "ready":
                            mounted[i] = Camera(**calibration["mount"])
    for i in indices:
        pose = camera if imu is None else with_gravity(camera, imu, stamps[i])
        source = "gravity" if pose is not camera else ("mount" if fixed else "default")
        if i in mounted:
            pose, source = mounted[i], "live_auto"
        seconds = (int(stamps[i]["uptime_ns"]) - int(stamps[0]["uptime_ns"])) / 1e9
        yield i, seconds, pose, source, lenses.get(i)


def calibrated_cameras(drive, indices, shape):
    """Pair the unmodified preview pose with the offline estimate for the same frame."""
    folder = PREDICTIONS / "ipm_calibration" / drive_id(drive)
    if not (folder / "calibration.json").is_file():
        raise ValueError(f"Run python -m nn.calibrate_ipm {drive.name} first")
    info = json.loads((folder / "calibration.json").read_text())
    if info["drive"] != folder.name or tuple(info["shape"]) != shape[:2]:
        raise ValueError(f"Calibration does not match {drive}")
    mount = Camera(**info["mount"])
    with (folder / "poses.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != info["frames"]:
        raise ValueError("Incomplete calibration")
    for i, t, original, _, lens in frame_cameras(drive, indices, shape):
        if (
            i >= len(rows)
            or int(rows[i]["frame"]) != i
            or not np.isclose(float(rows[i]["seconds"]), t, rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Calibration out of sync at frame {i}")
        pose = replace(
            mount, pitch_up_deg=float(rows[i]["pitch_up_deg"]), roll_deg=float(rows[i]["roll_deg"])
        )
        yield i, t, pose, "kalman_" + info["status"], lens, original


@torch.inference_mode()
def bird_view(frame, camera, ground, intrinsics_px=None):
    """Convert an OpenCV BGR frame into a BGRA image, preserving coverage as alpha."""
    grid = ground.sampling_grid(camera, frame.shape, intrinsics_px)
    rgb = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    bev = IPMEncoder.project(rgb[None].float() / 255, grid)[0]
    rgba = (bev.permute(1, 2, 0) * 255).round().byte().numpy()
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def comparison(frame, bev, ground, label, baseline=None, title="Kalman", baseline_title="Original"):
    """Keep guides on the review copy only. Distances are from the camera."""
    h = 405
    left = round(h * frame.shape[1] / frame.shape[0])
    right = round(h * ground.width_m / ground.forward_m)
    x, y = left + 36, 52
    gap = right + 18 if baseline is not None else 0
    panel = np.full((y + h + 18, x + gap + right + 74, 3), (30, 24, 19), np.uint8)
    ink, accent = (250, 247, 244), (213, 218, 104)

    def text(s, p, color=ink, size=0.55):
        cv2.putText(panel, s, p, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    text("CAMERA", (18, 32), accent)
    text(label, (120, 32))
    panel[y : y + h, 18 : 18 + left] = cv2.resize(frame, (left, h), interpolation=cv2.INTER_AREA)
    views = [(x, bev, f"IPM   {ground.width_m} x {ground.forward_m} m")]
    if baseline is not None:
        views = [(x, baseline, baseline_title), (x + gap, bev, title)]
    for x, view, heading in views:
        text(heading, (x, 32), accent)
        image = cv2.resize(view, (right, h), interpolation=cv2.INTER_AREA)
        canvas = panel[y : y + h, x : x + right]
        canvas[:] = np.where(image[:, :, 3:] > 0, image[:, :, :3], (48, 41, 34))
    step = max(5, 5 * int(np.ceil(ground.forward_m / 80)))
    for m in range(0, ground.forward_m + 1, step):
        v = y + round((h - 1) * (1 - m / ground.forward_m))
        cv2.line(panel, (x + right, v), (x + right + 6, v), accent)
        text(f"{m} m", (x + right + 12, v + 5), ink, 0.48)
    return panel


def export(drive, args):
    ground = GroundGrid(args.width_m, args.forward_m, args.pixels_per_m)
    folder = PREDICTIONS / ("ipm_kalman" if args.kalman else "ipm") / drive_id(drive)
    reader = cv2.VideoCapture(str(drive / "video.mp4"))
    try:
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise ValueError(f"Cannot open video in {drive}")
        indices = args.frames
        if indices is None:
            n = min(args.count, count)
            indices = [int((j + 0.5) * count / n) for j in range(n)]
        if min(indices) < 0 or max(indices) >= count:
            raise ValueError(f"Frame numbers must be between 0 and {count - 1}")
        shape = (
            int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
        )
        folder.mkdir(parents=True, exist_ok=True)
        indices = sorted(set(indices))
        poses = (
            calibrated_cameras(drive, indices, shape)
            if args.kalman
            else ((*row, None) for row in frame_cameras(drive, indices, shape, args.mount))
        )
        for i, seconds, pose, source, lens, original in poses:
            if not reader.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise ValueError(f"Cannot seek to frame {i}")
            ok, frame = reader.read()
            if not ok or frame.shape[:2] != shape:
                raise ValueError(f"Cannot decode frame {i}")
            bev = bird_view(frame, pose, ground, lens)
            name = f"frame_{i:06d}"
            label = f"{drive.name}    /    {i}    /    {seconds:.1f} s"
            baseline = bird_view(frame, original, ground, lens) if original else None
            title = {
                "kalman_tilt_only": "Kalman (tilt only)",
                "kalman_limited": "Kalman (limited data)",
            }.get(source, "Kalman")
            pair = comparison(frame, bev, ground, label, baseline, title)
            for suffix, image in [(".png", bev), ("_pair.jpg", pair)]:
                path = folder / (name + suffix)
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Could not write {path}")
            meta = dict(
                drive=drive.name,
                frame=i,
                seconds=seconds,
                grid=asdict(ground),
                mount=asdict(pose),
                tilt_source=source,
                intrinsics_px=lens,
            )
            (folder / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
            print(folder / (name + ".png"))
    finally:
        reader.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", nargs="?", help="phone drive name, defaults to latest")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--frames", nargs="+", type=int, help="zero-based raw video frames")
    group.add_argument("--count", type=int, default=4, help="evenly spaced samples (default 4)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mount", type=Path, help="fixed Camera JSON, overrides logged lens and tilt"
    )
    mode.add_argument("--kalman", action="store_true", help="use offline nn.calibrate_ipm results")
    parser.add_argument("--width-m", type=int, default=20)
    parser.add_argument("--forward-m", type=int, default=25)
    parser.add_argument("--pixels-per-m", type=int, default=20)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    drives = replay_drives(args.drive)
    if not drives:
        parser.error("No phone recordings")
    torch.set_num_threads(2)
    export(drives[0], args)


if __name__ == "__main__":
    main()
