"""Offline phone calibration and its integration with IPM replay."""

import json
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .ipm_calibration import (
    Motion,
    angles,
    estimate_mount,
    filter_speed,
    filter_tilt,
    focus_model,
    observe,
    rays,
    tracks,
)
from replay_navigation import Camera


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(height_m=1.52, yaw_left_deg=-7, pitch_up_deg=3, roll_deg=-2)
        t = np.arange(0, 12, 1 / 30)
        zeros = np.zeros((len(t), 2))
        self.motion = Motion(
            t,
            t * 0 + 10,
            t * 10,
            t >= 0,
            zeros + np.radians([3, -2]),
            np.zeros((len(t), 3)),
            zeros,
            0.0,
        )

    def test_gps_updates_between_frames_spike_and_outage(self):
        t = np.arange(0, 7, 0.1)
        fixes = np.array([0.0, 1.05, 2.05, 3.05, 6.25])
        gps = 5 + fixes
        gps[2] = 48
        speed, std, age = filter_speed(t, t, np.ones_like(t), fixes, gps, np.full_like(gps, 0.3))
        np.testing.assert_allclose(speed, 5 + t, atol=1e-6)
        self.assertGreater(age[30], 1.8)
        self.assertLess(age[31], 0.1)
        self.assertGreater(std[60], std[31])
        self.assertGreater(age[60], 2.8)
        self.assertLess(age[63], 0.1)

    def test_pairs_exclude_turns_and_unreliable_speed(self):
        motion = self.motion
        starts = [i for i, *_ in motion.pairs(12)]
        self.assertGreater(len(starts), 20)
        motion.reliable[:48] = False
        motion.rotation[48:, 1] = motion.time[48:] * np.radians(9)
        self.assertFalse(list(motion.pairs(12)))

    def test_phone_clocks_and_both_landscape_orientations(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)
            (drive / "timestamps.csv").write_text(
                "frame,uptime_ns,phone_unix_ns\n"
                "0,8000000000,21000000000\n1,8100000000,21100000000\n"
            )
            (drive / "gps.csv").write_text(
                "timestamp_ms,speed_m_s,speed_accuracy_m_s\n21000,12,0.3\n22000,12,0.3\n"
            )
            for sign in [-1, 1]:
                (drive / "imu.csv").write_text(
                    "uptime_ns,gravity_x_m_s2,gravity_y_m_s2,gravity_z_m_s2,"
                    "gyro_x_rad_s,gyro_y_rad_s,gyro_z_rad_s,accel_z_m_s2\n"
                    + "".join(
                        f"{t},{sign*9.7},{-sign*0.5},0.8,{sign*0.1},{sign*0.2},0.3,0\n"
                        for t in (8000000000, 8100000000)
                    )
                )
                motion = Motion.load(drive)
                np.testing.assert_allclose(motion.distance, [0, 1.2])
                np.testing.assert_allclose(motion.rotation[1], [0.02, 0.01, -0.03])
                self.assertAlmostEqual(motion.gravity[0, 1], np.arctan2(0.5, 9.7))
                self.assertGreater(motion.gravity[0, 0], 0)

    def test_tilt_filter_tracks_gyro_and_rejects_slow_grade(self):
        m = self.motion
        m.gravity[:, 0] += np.radians(4)
        m.tilt[100:104, 1] = np.radians(1)
        m.gravity += m.tilt
        out = filter_tilt(m, self.camera, fitted=True)
        np.testing.assert_allclose(out[:, 0], 3, atol=1e-6)
        self.assertGreater(out[100, 1] - out[99, 1], 0.9)
        self.assertAlmostEqual(filter_tilt(m, self.camera, fitted=False)[0, 0], 7)
        self.assertEqual(estimate_mount(Camera(), m, {}), (Camera(), []))

    def test_ekf_jacobian(self):
        x = np.array([0.08, -0.18, 1.5])
        z, jac = focus_model(x, 0.1)
        numerical = np.column_stack(
            [(focus_model(x + dx, 0.1)[0] - z) / 1e-7 for dx in np.eye(3) * 1e-7]
        )
        np.testing.assert_allclose(jac, numerical, atol=1e-6)

    def ground_tracks(self):
        # Generate two images independently with the renderer. Change focal length,
        # centre and camera orientation between exposures.
        k0 = np.array([865, 873, 623, 358])
        k1 = np.array([896, 887, 654, 365])
        spin = np.radians(np.array([0.3, -0.45, 0.24]))
        right, forward = np.meshgrid(np.linspace(-3, 3, 8), np.linspace(7, 15, 5))

        def pixels(z, k, turn):
            uv = self.camera.project((720, 1280), right.ravel(), z.ravel())[0]
            f = 640 / np.tan(np.radians(self.camera.horizontal_fov_deg / 2))
            xyz = rays(uv, np.array([f, f, 640, 360])) @ cv2.Rodrigues(turn)[0]
            return xyz[:, :2] / xyz[:, 2:] * k[:2] + k[2:]

        a = pixels(forward, k0, np.zeros(3))
        b = pixels(forward - 1.1, k1, spin)
        return (a, b, np.ones(len(a), bool)), k0, k1, spin, 1.1, self.motion.gravity[0]

    def test_metric_geometry_and_outlier_rejection(self):
        obs = observe(*self.ground_tracks())
        self.assertIsNotNone(obs)
        self.assertAlmostEqual(obs.height, self.camera.height_m, places=6)
        np.testing.assert_allclose(
            np.degrees(angles(obs.focus, np.radians(-2))), [3, -7], atol=1e-6
        )
        self.assertLess(obs.error_px(self.camera), 1e-6)
        self.assertGreater(obs.error_px(Camera()), 2)
        measurements = {i: obs for i in range(0, 360, 12)}
        measurements[0] = replace(obs, focus=np.array([0.3, 0.1]), height=2.3)
        mount, used = estimate_mount(Camera(), self.motion, measurements)
        self.assertNotIn(0, used)
        self.assertAlmostEqual(mount.height_m, 1.52, delta=0.01)
        self.assertAlmostEqual(mount.yaw_left_deg, -7, delta=0.05)
        self.assertAlmostEqual(mount.pitch_up_deg, 3, delta=0.05)

    def test_moving_objects_and_featureless_images_cannot_set_scale(self):
        (a, b, road), *rest = self.ground_tracks()
        self.assertIsNone(observe((a, b, ~road), *rest))
        self.assertIsNone(observe((a, a, road), rest[0], rest[0], np.zeros(3), 1.1, rest[-1]))
        frame = np.zeros((90, 160, 3), np.uint8)
        self.assertIsNone(tracks(frame, frame, np.zeros((3, 54, 96), np.uint8)))

    @unittest.skipUnless(find_spec("torch"), "optional torch dependency")
    def test_batch_skips_unfinished_video(self):
        from . import calibrate_ipm

        drives = [Path("unfinished"), Path("complete")]
        with (
            patch("sys.argv", ["calibrate_ipm", "--all"]),
            patch.object(calibrate_ipm, "replay_drives", return_value=drives),
            patch.object(calibrate_ipm, "calibrate", side_effect=[ValueError("open"), {}]) as run,
            patch("builtins.print") as log,
        ):
            calibrate_ipm.main()
        self.assertEqual([call.args[0] for call in run.call_args_list], drives)
        self.assertIn("Skipping unfinished", log.call_args.args[0])

    @unittest.skipUnless(find_spec("torch"), "optional torch dependency")
    def test_offline_poses_preserve_lens_and_require_matching_timestamps(self):
        from .preview_ipm import calibrated_cameras, frame_cameras

        with tempfile.TemporaryDirectory() as tmp, patch("nn.preview_ipm.PREDICTIONS", Path(tmp)):
            drive = Path(tmp) / "sample"
            drive.mkdir()
            (drive / "timestamps.csv").write_text("frame,uptime_ns,sequence,elapsed_ns\n0,7,1,0\n")
            lens = [50, 51, 49, 40]
            (drive / "observations.jsonl").write_text(
                json.dumps(dict(frame=0, uptime_ns=7, sequence=1, lens=dict(intrinsics_px=lens)))
            )
            folder = Path(tmp) / "ipm_calibration" / drive.name
            folder.mkdir(parents=True)
            data = dict(
                drive=drive.name,
                shape=[80, 100],
                frames=1,
                mount=dict(height_m=1.5, yaw_left_deg=2),
                status="limited",
            )
            (folder / "calibration.json").write_text(json.dumps(data))
            header = "frame,seconds,pitch_up_deg,roll_deg\n"
            (folder / "poses.csv").write_text(header + "0,0,1,-2\n")
            row = next(calibrated_cameras(drive, [0], (80, 100)))
            self.assertEqual(
                row[2], Camera(height_m=1.5, yaw_left_deg=2, pitch_up_deg=1, roll_deg=-2)
            )
            self.assertEqual(row[3:5], ("kalman_limited", lens))
            self.assertEqual(row[-1], next(frame_cameras(drive, [0], (80, 100)))[2])
            (folder / "poses.csv").write_text(header + "0,0.2,1,-2\n")
            with self.assertRaisesRegex(ValueError, "out of sync"):
                next(calibrated_cameras(drive, [0], (80, 100)))
