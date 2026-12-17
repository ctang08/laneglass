"""Exercise the shared YOLOP image transforms without loading local weights."""

import unittest
from unittest.mock import Mock

import numpy as np

from yolop import predict_masks, prepare_frame


class YoloPTests(unittest.TestCase):
    def test_letterbox_and_normalization(self):
        for height, width, crop in [(360, 640, (0, 140, 640, 360)), (640, 360, (140, 0, 360, 640))]:
            with self.subTest(height=height):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[:, :, 2] = 255
                inputs, actual = prepare_frame(frame)
                self.assertEqual(actual, crop)
                image = inputs["images"]
                self.assertEqual(image.shape, (1, 3, 640, 640))
                self.assertEqual(image.dtype, np.float32)
                expected = (np.array([1, 0, 0]) - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                np.testing.assert_allclose(image[0, :, 320, 320], expected, atol=1e-6)

    def test_masks_exclude_padding_and_restore_original_resolution(self):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        road = np.zeros((1, 2, 640, 640), dtype=np.float32)
        road[0, 1, 140:500, :320] = 1
        lane = np.zeros_like(road)
        lane[0, 1, :140] = 1
        session = Mock()
        session.run.return_value = (road, lane)
        pavement, paint = predict_masks(session, frame)
        self.assertEqual(pavement.shape, frame.shape[:2])
        self.assertTrue((pavement[:, :80] == 1).all())
        self.assertFalse(pavement[:, 80:].any())
        self.assertFalse(paint.any())


if __name__ == "__main__":
    unittest.main()
