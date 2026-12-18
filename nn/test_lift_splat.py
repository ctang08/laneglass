"""Synthetic geometry checks. The vehicle checkpoint is optional and stays local."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

if find_spec("torch"):
    import torch

    from replay_navigation import Camera

    from .compare_lss import measure
    from .lift_splat import Crop, forward_view, ipm_features, probe, scatter, splat
    from .validate_ipm import ground_points


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class LiftTests(unittest.TestCase):
    shape = (720, 1280)

    def test_inverse_crop_matches_frustum_and_excludes_unseen_pixels(self):
        crop = Crop.for_shape(self.shape)
        self.assertEqual((crop.width, crop.height, crop.top), (352, 198, 48))
        uv = crop.original(np.array([[0, 0], [351, 127], [175.5, 63.5]]))
        np.testing.assert_allclose(crop.normalized(uv), [[-1, -1], [1, 1], [0, 0]], atol=1e-6)
        prob = torch.zeros(2, 8, 22)
        prob[0, :, :11] = prob[1, :, 11:] = 1
        points, sd = probe(
            np.vstack([uv, [640, 660]]),
            Camera(yaw_left_deg=0, pitch_up_deg=0),
            self.shape,
            None,
            prob,
            torch.tensor([4.0, 12.0]),
        )
        np.testing.assert_allclose(points[:3, 1], [4, 12, 8], atol=1e-5)
        np.testing.assert_allclose(sd[:3], [0, 0, 4], atol=1e-5)
        self.assertTrue(np.isnan(points[-1]).all() and np.isnan(sd[-1]))

    def test_one_depth_recovers_ipm_with_logged_lens_and_tilt(self):
        cam = Camera(1.48, 75, -8, 2, -4)
        lens = [750, 800, 610, 355]
        uv = np.array([[780, 490]])
        target = ground_points(uv, cam, self.shape, lens)
        _, depth, _ = cam.project(self.shape, *target.T)
        bins = torch.tensor(depth, dtype=torch.float32)
        p = torch.ones(1, 8, 22)
        actual, _ = probe(uv, cam, self.shape, lens, p, bins)
        np.testing.assert_allclose(actual, target, atol=1e-5)

    def test_pool_uses_optical_depth_sums_channels_and_faces_forward(self):
        camera = Camera(1.5, 72, 0, 0)
        pixels = np.array([[740, 480], [740, 480]])
        depths = torch.tensor([8.25, 16.25])
        probability = torch.tensor([[[0.75, 0.5]], [[0.25, 0.5]]])
        features = torch.tensor([[[4.0, 2.0]], [[8.0, 4.0]]])
        pooled = splat(
            self.shape, camera, [800, 800, 640, 360], pixels, depths, probability, features
        )
        grid = forward_view(pooled)[0]
        self.assertEqual(grid.shape, (2, 50, 40))
        torch.testing.assert_close(grid[:, 33, 22], torch.tensor([4.0, 8.0]))
        torch.testing.assert_close(grid[:, 17, 24], torch.tensor([2.0, 4.0]))
        torch.testing.assert_close(grid.sum((1, 2)), torch.tensor([6.0, 12.0]))

    def test_checkpoint_clips_after_truncating_voxel_indices(self):
        xyz = np.array([[1, 2, -11], [1, 2, 10], [1, 2, -31], [50, 2, 0], [1, 50, 0]])
        grid = scatter(xyz, torch.ones((len(xyz), 1)))
        self.assertEqual(grid.sum().item(), 1)
        self.assertEqual(grid[0, 0, 102, 104], 1)

    def test_ipm_features_sample_calibrated_rays_and_mask_backwards(self):
        camera = Camera(1.5, 72, 0, 0)
        lens = [715, 830, 620, 350]
        features = torch.linspace(-1, 1, 22).repeat(1, 8, 1)
        result = ipm_features(self.shape, camera, lens, features)
        self.assertFalse(result[0, 0, :100].any())
        # BEV row 20, column 24 is 2.25 m right and 14.75 m forward.
        expected = 2 * (620 + 715 * 2.25 / 14.75) * 0.275 / 351 - 1
        self.assertAlmostEqual(forward_view(result)[0, 0, 20, 24].item(), expected, places=5)

    def test_marks_retain_misses_and_unreliable_motion(self):
        motion = SimpleNamespace(
            rotation=np.zeros((3, 3)),
            gravity=np.zeros((3, 2)),
            reliable=np.array([True, False, True]),
            distance=np.array([0, 1, 2]),
        )
        a = np.array([[1.0, 10.0], [1.0, 10.0]])
        b = np.array([[1.0, 8.0], [1.0, 9.0]])
        rows = {
            0: [(0, a, 1), (2, b, 1)],
            1: [(0, a, 1), (2, np.array([[1.0, 8.0], [np.nan, np.nan]]), np.nan)],
        }
        valid, miss = measure(rows, motion)
        self.assertEqual(valid["ipm_m"], 0)
        self.assertEqual(valid["lss_m"], 1)
        self.assertTrue(valid["both_in_grid"])
        self.assertFalse(valid["reliable"])
        self.assertFalse(miss["covered"])
        self.assertIsNone(miss["lss_m"])
