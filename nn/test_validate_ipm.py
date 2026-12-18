"""Independent geometry and sample selection checks for IPM validation."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("torch"):
    from replay_navigation import Camera

    from .calibrate_ipm import calibration_pairs
    from .ipm import GroundGrid
    from .ipm_calibration import Motion
    from .ribbon_vision import STRIDE
    from .validate_ipm import ground_points, score_pair, to_start, validation_pairs


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class ValidationTests(unittest.TestCase):
    def test_recover_known_marks_and_reject_horizon(self):
        camera = Camera(height_m=1.5, yaw_left_deg=0, pitch_up_deg=0)
        # Each point is one metre to the right. Vertical focal length is 800 px.
        pixels = np.array([[800, 600], [700, 480], [650, 420], [600, 360], [600, 300]])
        points = ground_points(pixels, camera, (720, 1280), [1000, 800, 600, 360])
        np.testing.assert_allclose(points[:3], [[1, 5], [1, 10], [1, 20]])
        self.assertTrue(np.isnan(points[3:]).all())

    def test_sparse_inverse_matches_dense_ipm_with_tilt_and_logged_lens(self):
        camera = Camera(height_m=1.44, pitch_up_deg=2, roll_deg=-5, yaw_left_deg=9)
        shape = (720, 1280)
        grid = GroundGrid(pixels_per_m=4)
        for lens in (None, [850, 810, 620, 345]):
            lookup = grid.sampling_grid(camera, shape, lens).numpy()
            v, u = np.where((abs(lookup) <= 1).all(axis=2))
            self.assertGreater(len(v), 500)
            pixels = (lookup[v, u] + 1) * [640, 360] - 0.5
            ground = ground_points(pixels, camera, shape, lens)
            np.testing.assert_allclose(grid.pixels(*ground.T), np.column_stack((u, v)), atol=1e-4)

    def test_right_and_left_arc_in_first_view(self):
        # A quarter circle of radius two ends 2 m forward, facing across the road.
        p = np.array([[1, 3]])
        np.testing.assert_allclose(to_start(p, np.pi, np.pi / 2), [[5, 1]])
        np.testing.assert_allclose(to_start(p, np.pi, -np.pi / 2), [[-5, 3]])
        np.testing.assert_allclose(to_start(p, 2, 0), [[1, 5]])

    def test_identical_support_stationary_clutter_and_scale_error(self):
        shape = (720, 1280)
        lens = [800, 800, 640, 360]
        poses = (Camera(1.2, 72, 0, 0), Camera(1.5, 72, 0, 0), lens)
        # Translate 2 m towards points 10 m ahead. Incorrect height shrinks
        # the perceived motion by 20%. The last point is off the grid.
        right = np.array([-2, -1, 0, 1, 2, 15])
        a = np.column_stack([640 + 80 * right, np.full(6, 480)])
        b = np.column_stack([640 + 100 * right, np.full(6, 510)])
        road = np.ones(6, bool)

        def score(x, y, use):
            return score_pair((x, y, use), poses, poses, shape, 2, 0, np.zeros(3))

        stats = score(a, b, road)
        self.assertEqual(stats["near"]["tracks"], 5)
        self.assertAlmostEqual(stats["near"]["shift_px"], np.hypot(20, 30))
        self.assertAlmostEqual(stats["all"]["original"]["drift_m"], 0.4)
        self.assertAlmostEqual(stats["all"]["original"]["signed_forward_m"], 0.4)
        self.assertAlmostEqual(stats["all"]["kalman"]["drift_m"], 0)
        self.assertAlmostEqual(stats["all"]["kalman"]["signed_forward_m"], 0)
        # A match at 6 m instead of 8 m implies too much approach.
        overshoot = score(a, b + [0, 50], road)["near"]["kalman"]
        self.assertAlmostEqual(overshoot["forward_m"], 2)
        self.assertAlmostEqual(overshoot["signed_forward_m"], -2)
        self.assertEqual(set(score(a, a, road)), {"raw"})
        self.assertEqual(score(a, b, ~road), {})
        # The filtered camera alone places point zero beyond the forward limit.
        a[0, 1] = 404
        self.assertEqual(score(a, b, road), {})

    def test_windows_exclude_calibration_and_bad_speed_but_allow_turns(self):
        t = np.arange(120) / 30
        zeros = np.zeros((len(t), 2))
        spin = np.zeros((len(t), 3))
        spin[:, 1] = np.radians(12) * np.maximum(t - 2, 0)
        m = Motion(t, t * 0 + 10, t * 10, t >= 0, zeros, spin, zeros, 0)
        m.reliable[60:72] = False
        reserved = {i for i, *_ in calibration_pairs(m)}
        checks = validation_pairs(m, 100)
        self.assertTrue(reserved)
        self.assertTrue(checks)
        for i, j, *_ in checks:
            self.assertNotIn(i, reserved)
            self.assertGreaterEqual(i, 72)
            self.assertLess(j, i + STRIDE)
        self.assertEqual(len(validation_pairs(m, 2)), 2)
        m.reliable[:] = False
        self.assertEqual(validation_pairs(m, 100), [])
