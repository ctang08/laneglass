"""Deterministic camera tests. No USB hardware, trained weights or recordings required."""

import json
import unittest
from concurrent.futures import Future
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from live_navigation import AutoCalibration, Camera, LiveSession, Renderer, Sensors, main
from auto_calibration import Reading
from nn.ipm_calibration import observe
from test_live_navigation import frame, gps, imu, packet, route
from test_live_recording import snapshot


SHAPE = (360, 640)
LENS = dict(intrinsics_px=[480, 470, 306, 174], rotation_deg=0)
MOUNT = Camera(height_m=1.52, yaw_left_deg=-7, pitch_up_deg=3, roll_deg=-2)


class Immediate:
    def submit(self, fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f


def ground(camera=MOUNT):
    """Move a flat grid 1 m towards the camera and recover its pose from the pixel tracks."""
    x, z = np.meshgrid(np.linspace(-3, 3, 8), np.linspace(7, 15, 5))
    k = np.array(LENS["intrinsics_px"])
    a, b = [camera.project(SHAPE, x.ravel(), z.ravel() - d, k)[0] for d in (0, 1)]
    return observe((a, b, np.ones(len(a), bool)), k, k, np.zeros(3), 1.0, np.radians((3, -2)))


def reading(t, **kw):
    return replace(Reading(t, 10, tuple(np.radians((3, -2))), (0, 0, 0), 0), **kw)


class MotionTests(unittest.TestCase):
    def test_route_free_causality_and_lens_sequence(self):
        session = LiveSession(Mock())
        fix = json.loads(gps())
        fix["speed_accuracy_m_s"] = 0.2
        session.packet(json.dumps(fix))
        for ms in range(0, 501, 10):
            row = json.loads(imu(ms, rate=0))
            row["gravity_m_s2"] = [-9.81, 0, 0]
            session.packet(json.dumps(row))
        session.packet(gps(500, speed=0))
        session.packet(packet("camera", sequence=260, uptime_ns=250000000, **LENS))
        snap = session.snapshot(frame(250))
        self.assertIsNone(snap.lens)
        self.assertFalse(snap.calibration_motion.pause)
        self.assertEqual(snap.calibration_motion.speed, 6)
        self.assertIsNone(snap.route)
        session.packet(packet("camera", sequence=500, uptime_ns=500000000, **LENS))
        snap = session.snapshot(frame(500))
        self.assertEqual(snap.lens, LENS)
        self.assertIn("travel", snap.calibration_motion.pause)

    def test_stale_poor_speed_turn_and_remount(self):
        s = Sensors()
        s.fix(0, 10, 2, 2)
        for i in range(30):
            s.motion(i / 100, (0, 0, 0), (9.81, 0, 0), 0)
        self.assertEqual(s.sample(0.29).pause, "Uncertain speed")
        self.assertEqual(s.sample(0.45).pause, "Waiting for motion")
        s.fix(0.3, 10, 2, 0.2)
        for i in range(30, 90):
            s.motion(i / 100, (0.22, 0, 0), (9.81, 0, 0), 0)
        self.assertEqual(s.sample(0.89).pause, "Waiting for steady travel")
        for i in range(90, 200):
            s.motion(i / 100, (0, 0, 0), (9.81, 0, 0), 0)
        self.assertEqual(s.sample(1.99).pause, "Waiting for GPS")
        before = s.generation
        s.motion(2, (0, 1.5, 0), (9.81, 0, 0), 0)
        self.assertGreater(s.generation, before)
        s.motion(2.01, (0, 0, 0), (0, 0, 9.81), 0)
        self.assertIn("upright", s.sample(2.01).pause)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.obs = Mock(return_value=ground())
        self.c = AutoCalibration(Camera(), Immediate(), self.obs)
        self.image = np.zeros((*SHAPE, 3), np.uint8)
        self.i = 0

    def advance(self, count, lens=LENS, **kw):
        for _ in range(count):
            pose = self.c.update(self.image, reading(self.i / 30, **kw), lens)
            self.i += 1
        return pose

    def test_good_driving_uses_exposure_seconds_not_frame_count(self):
        for fps in (15, 24, 30, 60):
            with self.subTest(fps=fps):
                c = AutoCalibration(Camera(), Immediate(), self.obs)
                for i in range(21 * fps):
                    if c.update(self.image, reading(i / fps), LENS):
                        break
                self.assertIsNotNone(c.mount)
                self.assertTrue(20 <= i / fps < 20.5)

    def test_twenty_qualified_seconds_with_interruption(self):
        self.assertIsNone(self.advance(300))
        self.advance(3, pause="Waiting for travel")
        seconds = self.c.seconds
        self.assertTrue(9 < seconds <= 10)
        self.advance(900, pause="Waiting for travel")
        self.assertEqual(self.c.seconds, seconds)
        self.assertIsNone(self.advance(290))
        camera, k = self.advance(55)
        self.assertAlmostEqual(camera.height_m, 1.52, delta=0.01)
        self.assertAlmostEqual(camera.yaw_left_deg, -7, delta=0.05)
        self.assertAlmostEqual(camera.pitch_up_deg, 3, delta=0.05)
        self.assertAlmostEqual(camera.roll_deg, -2, delta=0.01)
        np.testing.assert_array_equal(k, LENS["intrinsics_px"])
        self.assertEqual(self.c.report()["state"], "ready")
        self.assertEqual(self.c.seconds, 20)
        self.assertLess(self.c.error, 0.1)
        self.assertIsNotNone(self.advance(1, pause="Waiting for travel"))
        self.assertIsNone(self.advance(1, lens=None))
        self.assertIsNone(self.advance(1, lens=dict(LENS, intrinsics_px=[400, 400, 320, 560])))
        self.assertIsNone(self.advance(1, pause="Waiting for motion", motion_valid=False))
        self.assertIsNotNone(self.advance(1))
        self.assertIsNone(self.advance(1, generation=1))
        self.assertEqual(self.c.seconds, 0)

    def test_turn_blank_frames_and_stale_worker_cannot_advance(self):
        for i in range(300):
            self.advance(1, rotation=(0, 0.2 * i / 30, 0))
        self.assertFalse(self.obs.called)
        self.obs.return_value = None
        self.assertIsNone(self.advance(660))
        self.assertEqual(self.c.seconds, 0)
        self.assertIn("pavement", self.c.reason)
        f = Future()
        f.set_running_or_notify_cancel()
        self.c.executor = Mock()
        self.c.executor.submit.return_value = f
        self.advance(40)
        self.c.executor.submit.assert_called_once()
        self.advance(1, generation=3)
        f.set_result(ground())
        self.advance(1, generation=3)
        self.assertFalse(self.c.samples)

    def test_changing_mount_cannot_use_old_estimate(self):
        self.assertIsNotNone(self.advance(630))
        self.obs.return_value = ground(replace(MOUNT, yaw_left_deg=5))
        self.assertIsNone(self.advance(48))
        self.assertLess(self.c.seconds, 1)
        self.assertIsNone(self.advance(5, lens=dict(LENS, rotation_deg=180)))
        self.assertEqual(self.c.seconds, 0)
        self.advance(60)
        self.assertGreater(self.c.seconds, 0)
        self.i += 60
        self.assertIsNone(self.advance(1))
        self.assertEqual(self.c.seconds, 0)

    def test_check_pairs_can_veto_and_collection_continues(self):
        bad = ground()
        bad.end += 0.05
        self.obs.side_effect = [bad if i % 5 == 4 else ground() for i in range(56)]
        self.assertIsNone(self.advance(650))
        self.assertEqual(self.c.seconds, 20)
        self.assertGreater(self.c.error, 4)
        self.obs.side_effect = None
        self.assertIsNotNone(self.advance(850))
        self.assertLessEqual(len(self.c.samples), 64)

    def test_renderer_waits_then_uses_pose_and_current_lens(self):
        renderer = Renderer(Camera(), True, calibration=self.c)
        snap = snapshot(0, route())
        snap.calibration_motion = reading(0)
        snap.lens = LENS
        result = renderer(snap, self.image.copy())
        self.assertFalse(result.drawn)
        self.assertIn("Calibrating", result.status)
        self.assertEqual(result.observation["calibration"]["state"], "collecting")
        self.i = 1
        self.advance(635)
        snap.calibration_motion = reading(self.i / 30)
        snap.lens = dict(LENS, intrinsics_px=[486, 480, 315, 175])
        with patch("live_navigation.draw", return_value=True) as draw:
            result = renderer(snap, self.image.copy())
        self.assertTrue(result.drawn)
        self.assertEqual(result.observation["calibration"]["state"], "ready")
        self.assertAlmostEqual(draw.call_args.args[1].height_m, 1.52, delta=0.01)
        np.testing.assert_equal(draw.call_args.kwargs["intrinsics_px"], snap.lens["intrinsics_px"])
        json.dumps(result.observation, allow_nan=False)

    def test_manual_mount_and_explicit_disable_bypass_automatic_setup(self):
        for args in (["--mount", "example.json"], ["--no-auto-calibration"], []):
            with self.subTest(args=args), patch("sys.argv", ["preview", *args]), patch(
                "live_navigation.preview"
            ) as show, patch("live_navigation.find_spec", return_value=True), patch(
                "pathlib.Path.read_text", return_value="{}"
            ), patch(
                "pathlib.Path.is_file", return_value=True
            ), patch(
                "pathlib.Path.is_dir", return_value=True
            ):
                main()
                self.assertEqual(show.call_args.args[-1] is None, bool(args))


if __name__ == "__main__":
    unittest.main()
