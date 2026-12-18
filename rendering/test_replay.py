"""Deterministic geometry checks using synthetic phone data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from drive_paths import drive_id, mark_trained, replay_drives, resolve_drive
from replay_navigation import Camera, draw
from trajectory import Trajectory, attitude, fuse, speed_delay, validate_time


def turning_drive(sign):
    # Face north, wait 5 s, resume, then turn through 90 degrees.
    t = np.arange(0.0, 21.0, 0.05)
    tg = np.arange(21.0)
    speed = np.full_like(tg, 4.0)
    speed[4:10] = 0
    yaw = sign * np.clip((t - 11) / 4, 0, 1) * np.pi / 2
    velocity = np.column_stack((np.sin(yaw), np.cos(yaw))) * np.interp(t, tg, speed)[:, None]
    gps = np.cumsum(velocity * 0.05, axis=0)[::20]
    gps[6, 0] += 3  # apparent sideways GPS jump during the stop
    return Trajectory(t, *fuse(t, yaw, tg, gps, speed, np.full_like(tg, 3.0)), 0.0)


class DriveSelectionTests(unittest.TestCase):
    def test_grouped_and_legacy_drives_use_the_same_timeline(self):
        with TemporaryDirectory() as temp, patch("drive_paths.DRIVES", Path(temp)):
            root = Path(temp)
            first = root / "unseen_data" / "drive_2026-01-01_12-00-00_test"
            middle = root / "drive_20260102_090000_000000_abcd1234"
            latest = root / "trained" / "drive_2026-01-03_09-00-00"
            for folder in (first, middle, latest):
                folder.mkdir(parents=True)
                (folder / "imu.csv").touch()
            (root / "drive_ids.csv").write_text(f"folder,original_id\n{first.name},drive_old\n")
            self.assertEqual(replay_drives(all_drives=True), [first, middle, latest])
            self.assertEqual(replay_drives(), [latest])
            self.assertEqual(resolve_drive("drive_old"), first)
            self.assertEqual(drive_id(first), "drive_old")
            self.assertEqual(resolve_drive(first.name), first)
            self.assertEqual(resolve_drive(first.relative_to(root)), first)
            self.assertEqual(resolve_drive(middle.name), middle)

    def test_only_training_inputs_move_and_never_overwrite(self):
        with TemporaryDirectory() as temp, patch("drive_paths.DRIVES", Path(temp)):
            root = Path(temp)
            train = root / "not_trained" / "drive_1"
            held_out = root / "not_trained" / "drive_2"
            external = root / "custom" / "drive_3"
            for folder in (train, held_out, external):
                folder.mkdir(parents=True)
            mark_trained([train, external])
            self.assertEqual(resolve_drive(train.name), root / "trained" / train.name)
            self.assertTrue(held_out.is_dir())
            self.assertTrue(external.is_dir())
            train.mkdir()
            with self.assertRaises(FileExistsError):
                mark_trained([train])
            with self.assertRaises(ValueError):
                resolve_drive(train.name)

    def test_automatic_selection_requires_phone_motion(self):
        with TemporaryDirectory() as temp, patch("drive_paths.DRIVES", Path(temp)):
            self.assertEqual(replay_drives(), [])
            first, second, camera = [Path(temp) / f"drive_{n}" for n in range(3)]
            for folder in (first, second, camera):
                folder.mkdir()
            for folder in (first, second):
                (folder / "imu.csv").touch()
            self.assertEqual(replay_drives(), [second])
            self.assertEqual(replay_drives(all_drives=True), [first, second])
            self.assertEqual(replay_drives(first.name), [first])
            self.assertEqual(replay_drives(str(second)), [second])


class ReplayTests(unittest.TestCase):
    def test_long_drive_corrects_gyro_drift_across_angle_wrap(self):
        # A northbound car, with a slowly drifting gyro reference crossing pi.
        t = np.arange(0, 900, 0.05)
        tg = np.arange(900.0)
        yaw = np.pi + np.radians(np.linspace(-8, 8, len(t)))
        gps = np.column_stack((tg * 0, tg * 20))
        track = Trajectory(
            t, *fuse(t, yaw, tg, gps, tg * 0 + 20, tg * 0 + 2), 0
        )
        for i in [0, len(t) // 2, len(t) - 100]:
            self.assertLess(abs(track.ahead(i)[1][120]), 0.3)
        self.assertTrue(track.valid.all())

    def test_both_turns_visible_while_stopped(self):
        for sign in (-1, 1):
            drive = turning_drive(sign)
            at_stop = drive.ahead(100)
            self.assertGreater(sign * at_stop[1][-1], 20)
            self.assertGreater(at_stop[2][-1], 5)
            np.testing.assert_allclose(at_stop, drive.ahead(160), atol=1e-7)
            self.assertIsNone(drive.ahead(len(drive.time) - 1))

    def test_reverse_excluded(self):
        drive = turning_drive(1)
        drive.valid[120:160] = False
        self.assertIsNone(drive.ahead(130))
        self.assertIsNone(drive.ahead(119))

    def test_single_backward_fix_at_red_light_does_not_break_preview(self):
        t = np.arange(0, 25, 0.05)
        tg = np.arange(25.0)
        speed = np.full_like(tg, 4.0)
        speed[4:15] = 0
        gps = np.column_stack((np.zeros_like(tg), np.cumsum(speed)))
        gps[13, 1] -= 1
        track = Trajectory(t, *fuse(t, np.zeros_like(t), tg, gps, speed, np.full_like(tg, 3)), 0)
        self.assertTrue(track.valid.all())
        self.assertIsNotNone(track.ahead(120))
        self.assertAlmostEqual(track.distance[120], track.distance[240])

    def test_sustained_backwards_travel(self):
        t = np.arange(0, 18, 0.05)
        tg = np.arange(18.0)
        speed = np.full_like(tg, 5.0)
        north = np.cumsum(np.where(tg < 5, -speed, speed))
        gps = np.column_stack((np.zeros_like(tg), north))
        track = Trajectory(t, *fuse(t, np.zeros_like(t), tg, gps, speed, np.full_like(tg, 3)), 0)
        self.assertIsNone(track.ahead(40))
        self.assertIsNotNone(track.ahead(160))

    def test_depth_and_left_right(self):
        camera = Camera(yaw_left_deg=0, pitch_up_deg=0)
        xy, z, _ = camera.project(
            (720, 1280), np.array([-1.0, 0.0, 1.0]), np.array([5.0, 10.0, 20.0])
        )
        self.assertTrue(np.all(np.diff(xy[:, 1]) < 0))
        self.assertLess(xy[0, 0], 640)
        self.assertEqual(xy[1, 0], 640)
        self.assertGreater(xy[2, 0], 640)
        np.testing.assert_allclose(z, [5, 10, 20])

    def test_mask_hides_ribbon(self):
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        mask = np.zeros((180, 320), dtype=np.uint8)
        path = turning_drive(-1).ahead(120)
        draw(image, Camera(), path, 0, mask)
        self.assertFalse(image.any())
        mask[:, :160] = 255
        draw(image, Camera(), path, 0, mask)
        self.assertTrue(image[:, :320].any())
        self.assertFalse(image[:, 321:].any())

    def test_velocity_lag_from_acceleration(self):
        ti = np.arange(0.0, 75.0, 0.01)
        tg = np.arange(0.0, 75.0)
        accel = 2 * np.cos(1.25 * ti)
        speed = 7 + 2 / 1.25 * np.sin(1.25 * (tg - 0.7))
        self.assertAlmostEqual(speed_delay(ti, accel, tg, speed), 0.7, places=2)
        self.assertEqual(speed_delay(ti, np.zeros_like(accel), tg, speed), 0)
        self.assertEqual(speed_delay(ti, accel, tg, np.ones_like(tg)), 0)

    def test_compensating_lag_extends_turn_across_intersection(self):
        t = np.arange(0.0, 21.0, 0.05)
        tg = np.arange(21.0)
        yaw = -np.clip((t - 9) / 4, 0, 1) * np.pi / 2
        speed = np.clip((tg - 7) * 1.5, 0, 6)
        real_speed = np.interp(t + 0.8, tg, speed)
        velocity = np.column_stack((np.sin(yaw), np.cos(yaw))) * real_speed[:, None]
        gps = np.cumsum(velocity * 0.05, axis=0)[::20]

        def endpoint(delay):
            tr = Trajectory(t, *fuse(t, yaw, tg, gps, speed, np.full_like(tg, 3), delay), 0)
            return tr.ahead(80)[2][-1]

        self.assertGreater(endpoint(0.8), endpoint(0.0) + 1.0)

    def test_attitude_relative_to_grade_and_stationary_dwell(self):
        t = np.arange(0.0, 30.0, 0.05)
        distance = np.maximum(0.0, t - 10.0) * 3.0
        gravity = np.vstack((-np.ones_like(t), np.zeros_like(t), np.full_like(t, 0.07)))
        pitch, roll = attitude(t, t, gravity, distance)
        np.testing.assert_allclose(pitch, 0.0, atol=1e-8)
        np.testing.assert_allclose(roll, 0.0, atol=1e-8)
        gravity[2, t < 10] = -0.04
        pitch, _ = attitude(t, t, gravity, distance)
        self.assertLess(pitch[25], 0.0)
        self.assertAlmostEqual(pitch[25], pitch[175])
        self.assertLessEqual(np.max(np.abs(pitch)), 1.6)

    def test_bad_timing_rejected(self):
        for clock in ([0, 0], [0, np.nan], [0, 10], [0, -1]):
            with self.assertRaises(ValueError):
                validate_time(np.array(clock), "sensor", 1)


if __name__ == "__main__":
    unittest.main()
