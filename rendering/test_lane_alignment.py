"""Straight-road alignment tests with synthetic paint and motion."""

import unittest

import cv2
import numpy as np

from lane_alignment import align_projection, lane_center, smooth_centers, straight_weight
from trajectory import Trajectory


class LaneAlignmentTests(unittest.TestCase):
    @staticmethod
    def pavement(left=True, right=True):
        frame = np.full((360, 640, 3), 95, np.uint8)
        if left:
            cv2.line(frame, (335, 205), (185, 305), (22, 194, 235), 4)
        if right:
            cv2.line(frame, (385, 205), (485, 305), (240, 240, 240), 4)
        return frame

    def test_detects_sloped_lane_center(self):
        center = lane_center(self.pavement())
        self.assertIsNotNone(center)
        np.testing.assert_allclose(center, [356.25, 336.25], atol=3)

    def test_requires_both_boundaries(self):
        for left, right in [(False, False), (False, True), (True, False)]:
            self.assertIsNone(lane_center(self.pavement(left, right)))

    def test_single_frame_distraction(self):
        samples = np.full((25, 2), np.nan)
        samples[12] = [368.0, 305.0]
        self.assertFalse(smooth_centers(samples).any())
        samples[5:12] = samples[13:20] = [350.0, 340.0]
        result = smooth_centers(samples)
        np.testing.assert_allclose(result[12], [350.0, 340.0, 1.0])
        self.assertEqual(result[0, 2], 0.0)

    def test_corrects_angle_and_retains_bend(self):
        # Points beyond 24 metres curve right. The straight part can be
        # aligned without straightening the end of the trajectory.
        points = np.array(
            [[340.0, 305], [340.0, 300], [340.0, 220], [340.0, 205], [367.0, 200], [403.0, 200]]
        )
        distances = np.array([4, 6, 16, 20, 28, 32])
        original = points.copy()
        for lane in (None, [355, 335, 0], [465, 445, 1]):
            align_projection(points, distances, (360, 640), lane)
            np.testing.assert_array_equal(points, original)
        align_projection(points, distances, (360, 640), [355, 335, 1])
        np.testing.assert_allclose(points[1:3, 0], [335, 355], atol=1)
        np.testing.assert_array_equal(points[:, 1], original[:, 1])
        self.assertAlmostEqual(points[-1, 0] - points[-2, 0], 36.0)

    def test_turn_and_stationary_gates(self):
        t = np.arange(0.0, 16.0, 0.05)
        heading = np.clip(t - 7, 0, 3) * np.pi / 6
        for sign in (-1, 1):
            track = Trajectory(
                t,
                heading * sign,
                np.zeros((len(t), 2)),
                np.maximum(0, t - 1) * 10.0,
                np.ones_like(t, bool),
                0.0,
            )
            weights = straight_weight(track)
            self.assertEqual(weights[0], 0)
            self.assertEqual(weights[40], 1)
            self.assertEqual(weights[120], 0)
            self.assertEqual(weights[160], 0)


if __name__ == "__main__":
    unittest.main()
