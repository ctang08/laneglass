"""Synthetic tests for the CULane adapter and one-frame comparison."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("torch"):
    import torch

    from .compare_condlane import pair, comparison, measurements
    from .condlanenet import MEAN, STD, decode, prepare, seeds


def line(a, b, stop=300):
    return dict(xy=[[a, 220], [b, stop]], score=0.9)


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class LaneComparisonTests(unittest.TestCase):
    def test_keep_bgr_and_crop_fraction(self):
        frame = np.zeros((590, 1640, 3), np.uint8)
        frame[270:] = [10, 50, 90]
        x, top = prepare(frame)
        self.assertEqual(top, 270)
        self.assertEqual(x.shape, (320, 800, 3))
        np.testing.assert_allclose(x[0, 0], (np.array([10, 50, 90]) - MEAN) / STD)
        self.assertEqual(prepare(np.zeros((720, 1280, 3), np.uint8))[1], 329)

    def test_seed_threshold_neighborhood_and_duplicate_group(self):
        hm = torch.zeros(20, 50)
        hm[3, 2:4] = torch.tensor([0.91, 0.88])
        hm[3, 6] = 0.73
        hm[8, 7] = 0.9
        hm[7, 20] = 0.5
        self.assertEqual(seeds(hm), [(3, 6), (8, 7)])

    def test_dynamic_filter_offset_row_padding_and_source_pixels(self):
        heat = torch.zeros(20, 50)
        params = torch.zeros(134, 20, 50)
        features = torch.zeros(64, 80, 200)

        def extent(x):
            result = torch.zeros(x.shape[0], 2, x.shape[-1])
            result[:, 1, 2:5] = 1
            return result

        args = (heat, params, features, extent, (590, 1640), 270)
        self.assertEqual(decode(*args), [])
        heat[2, 3] = 0.75
        features[0, :, 17] = 100
        params[2, 2, 3] = 1
        params[-1, 2, 3] = 2.19 + 0.25
        [(confidence, xy)] = decode(*args)
        self.assertEqual(confidence, 0.75)
        np.testing.assert_allclose(xy[:, 0], 17.25 * 4 * 1640 / 800, atol=0.001)
        np.testing.assert_allclose(xy[:, 1], [274, 278, 282, 286, 290])

    def test_nearest_bracketing_curves_and_geometry(self):
        left, right = line(260, 145), line(380, 495)
        self.assertEqual(pair([right, line(190, 20), left]), ((2, 0), "pair"))
        self.assertEqual(pair([left, left]), (None, "no bracket"))
        self.assertEqual(pair([line(260, 145, 299), right]), (None, "no bracket"))
        self.assertEqual(pair([line(205, 60), right]), (None, "width"))
        self.assertEqual(pair([left, line(315, 305), right]), (None, "near center"))
        self.assertEqual(pair([left, line(345, 351)]), (None, "slope"))

    def test_render_and_score_without_paint(self):
        raw = np.zeros((720, 1280, 3), np.uint8)
        row = dict(frame=1, seconds=0.033, paint=None, lines=[line(260, 145), line(380, 495)])
        values = measurements(row)
        self.assertEqual((values["cond_pair"], values["paint_pair"]), (1, 0))
        self.assertEqual(values["cond_right_near"], 495)
        view = comparison(raw, row)
        self.assertEqual(view.shape, (440, 1280, 3))
        self.assertFalse(raw.any())
        self.assertTrue(view[260, 900].any())
        row.update(paint=[[260, 145], [380, 495]], lines=[])
        self.assertEqual(measurements(row)["cond_pair"], 0)
        self.assertIsNone(measurements(row)["cond_left_far"])
        self.assertTrue(comparison(raw, row)[260, 260].any())
