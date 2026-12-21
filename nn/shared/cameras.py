"""Read per-frame camera geometry from recordings and optional offline poses."""

import csv
import json
from dataclasses import replace

import numpy as np

from drive_paths import PREDICTIONS, drive_id
from replay_navigation import Camera
from trajectory import read_columns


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
        raise ValueError(f"Missing offline camera calibration for {drive.name}")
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
