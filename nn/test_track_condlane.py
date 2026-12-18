"""Causal motion, projection, association and gap accounting on synthetic inputs."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("torch"):
    from replay_navigation import Camera
    from .track_condlane import (
        Odometry,
        Tracker,
        advance,
        image_curve,
        road_curve,
        sample,
        summary,
    )
    from .validate_ipm import to_start


def stripe(x, slope=0.0, end=24):
    z = np.arange(5.0, end + 1.0)
    return np.column_stack([x + slope * (z - 8), z])


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class MotionTests(unittest.TestCase):
    def test_inverse_motion_and_yaw_sign(self):
        p = np.array([[1.0, 15.0], [-1.0, 10.0]])
        np.testing.assert_allclose(advance(p, 2.0, 0.0), [[1.0, 13.0], [-1.0, 8.0]])
        for yaw in (0.2, -0.2):
            np.testing.assert_allclose(advance(to_start(p, 2.0, yaw), 2.0, yaw), p)
        self.assertLess(advance(p, 0.0, 0.1)[0, 0], 0.0)

    def test_odometry_at_exposure_and_stale_clocks(self):
        od = Odometry()
        self.assertIsNone(od.pose(0.0))
        od.fix(0.0, 0, 0, 10.0, 0, 1, 1)
        od.motion(0.0, 0.1, 0.0, 0.0)
        od.motion(0.01, 0.1, 0.0, 0.0)
        np.testing.assert_allclose(od.pose(0.015), [0.15, 0.0015])
        self.assertIsNone(od.pose(0.2))
        od.motion(1.6, 0.1, 0.0, 0.0)
        self.assertIsNone(od.pose(1.6))
        self.assertEqual(od.last_break, 1.6)

    def test_visible_road_only(self):
        camera = Camera(pitch_up_deg=-3.0)
        for lens in (None, np.array([440.0, 435.0, 321.0, 181.0])):
            pixels = image_curve(stripe(1.6, end=36), camera, lens)
            points = road_curve(dict(xy=np.vstack([pixels[::-1], [400.0, 300.0]])), camera, lens)
            self.assertLessEqual(points[-1, 1], 25.0)
            self.assertGreater(points[0, 1], 5.0)
            np.testing.assert_allclose(sample(points), 1.6)
            self.assertIsNone(sample(stripe(1.0, end=11)))

    def test_one_boundary_refresh_and_wrong_divider(self):
        tracker = Tracker()
        a, b = stripe(-1.8, 0.1), stripe(1.7)
        self.assertEqual(tracker.update(0, 0.0, [a, b], (0, 1), None), "detected")
        self.assertEqual(tracker.update(1, 0.05, [stripe(-5), b], None, (1.0, 0.0)), "carried")
        self.assertEqual([m.frame for m in tracker.marks], [0, 1])
        self.assertAlmostEqual(sample(tracker.marks[0].points)[0], -1.7)
        self.assertEqual(tracker.update(2, 0.1, [a, b], None, (1.0, 0.0)), "rematched")
        self.assertEqual(tracker.update(3, 0.15, [a, b], None, None), "missing")

    def test_expiry_and_finite_distance(self):
        for elapsed, travel in ((0.51, 1.0), (0.4, 13.0)):
            tracker = Tracker()
            tracker.update(0, 0.0, [stripe(-2.0), stripe(2.0)], (0, 1), None)
            self.assertEqual(tracker.update(1, elapsed, [], None, (travel, 0.0)), "missing")

    def test_suppress_widening_and_reacquire(self):
        tracker = Tracker()
        a, b = stripe(-2.4), stripe(2.4)
        tracker.update(0, 0.0, [a, b], (0, 1), None)
        self.assertEqual(tracker.update(1, 0.1, [stripe(-2.8), b], None, (1.0, 0.0)), "width")
        self.assertAlmostEqual(tracker.width(), 5.2)
        self.assertEqual(tracker.update(2, 0.15, [stripe(-1.0), b], (0, 1), (0.5, 0.0)), "detected")

    def test_controls_and_ambiguous_observations(self):
        a, b = stripe(-2.0, 0.15), stripe(1.7)
        for tracker in [Tracker(), Tracker(warp=False), Tracker(refresh=False)]:
            tracker.update(0, 0.0, [a, b], (0, 1), None)
            tracker.update(1, 0.1, [a, a, b], None, (2.0, 0.0))
            left, right = tracker.marks
            self.assertEqual(left.frame, 0)
            self.assertAlmostEqual(sample(left.points)[0], -1.7 if tracker.warp else -2.0)
            self.assertEqual(right.frame, int(tracker.refresh))

    def test_gaps_include_first_and_last_exposure(self):
        rows = [
            dict(frame=i, seconds=t, paint=0, cond=1, motion=i == 1, hold=1, coast=1, static=1)
            for i, t in enumerate([1.0, 1.05, 1.1, 1.2])
        ]
        data = summary(rows, 1.4)
        self.assertAlmostEqual(data["motion"]["longest_s"], 0.3)
        self.assertEqual(data["motion"]["gaps"][1]["last"], 3)
        self.assertAlmostEqual(data["paint"]["longest_s"], 0.4)
        self.assertEqual(data["cond"]["gaps"], [])
