"""Synthetic checks. No phone recordings, labels or stored weights are needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from nn.ribbon_net import ARMS, N
from replay_navigation import Camera

from drives import plan_source, split, targets
from ribbon01 import HEIGHT, MODES, WIDTH, Ribbon01, trajectory_nll
from train import decode


class PixelPaths(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = Ribbon01()
        self.rgb = torch.rand(2, 3, 108, 192)
        self.nodes = torch.zeros(2, N, 8)
        self.nodes[:, :, 2] = 1
        self.nodes[:, :, 7] = 1
        self.arms = torch.zeros(2, N, ARMS, 5)

    @torch.no_grad()
    def test_softmax_matches_dense_image_and_ignores_padding(self):
        self.nodes[0, 6:] = 0
        inputs = self.rgb, self.nodes, self.arms
        pred = self.model(*inputs)
        self.assertEqual(pred.paths.shape, (2, MODES, N, 2))
        torch.testing.assert_close(pred.probabilities.sum(-1), torch.ones(2))
        pixels = pred.pixels()
        self.assertEqual(pixels.shape, (2, N, HEIGHT, WIDTH))
        torch.testing.assert_close(pixels.sum((-2, -1)), self.nodes[..., 7])
        scores, x, y = self.model.logits(*inputs)
        direct = (x[0, :, 3, None, :] + y[0, :, 3, :, None]).flatten(1).softmax(-1)
        expected = scores[0].softmax(-1) @ direct
        torch.testing.assert_close(pixels[0, 3].flatten(), expected)

    def test_loss_ignores_unknowns_and_reaches_both_encoders(self):
        self.arms[:, 0, 0] = 1
        logits = self.model.logits(self.rgb, self.nodes, self.arms)
        target = torch.zeros(2, N, 2, dtype=torch.long)
        valid = torch.zeros(2, N, dtype=torch.bool)
        self.assertEqual(trajectory_nll(logits, target, valid).item(), 0)
        valid[0, :3] = True
        loss = trajectory_nll(logits, target, valid)
        target[~valid] = -999
        torch.testing.assert_close(loss, trajectory_nll(logits, target, valid))
        loss.backward()
        for layer in (self.model.graph, self.model.visual, self.model.attention, self.model.score):
            norm = sum(p.grad.abs().sum() for p in layer.parameters())
            self.assertTrue(torch.isfinite(norm) and norm > 0)

    def test_one_mode_for_whole_path(self):
        scores = torch.zeros(1, MODES)
        x = torch.tensor(
            [[[[5.0, -5.0], [5.0, -5.0]], [[-5.0, 5.0], [-5.0, 5.0]], [[-5.0, 5.0], [-5.0, 5.0]]]]
        )
        valid = torch.ones(1, 2, dtype=torch.bool)
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        logits = scores, x, torch.zeros(1, MODES, 2, 1)
        consistent = trajectory_nll(logits, target, valid)
        target[0, 1, 0] = 1
        self.assertGreater(trajectory_nll(logits, target, valid), consistent + 3)

    @torch.no_grad()
    def test_decode_respects_most_likely_path(self):
        pred = self.model(self.rgb, self.nodes, self.arms)
        pred.paths[:, 0] = 0
        pred.paths[:, 1] = 9
        pred.paths[:, 2] = 30
        pred.probabilities[:] = torch.tensor([0.35, 0.45, 0.20])
        _, best = decode(pred, (720, 1280))
        np.testing.assert_array_equal(best, 37.5)


class DriveInputs(unittest.TestCase):
    def test_exclude_behind_camera_offscreen_untrusted_and_blocked(self):
        camera = Camera(pitch_up_deg=0, yaw_left_deg=0)
        points = np.array([[0, 10], [0, -10], [20, 10], [0, 15], [0, 25]])
        vehicles = np.zeros((HEIGHT, WIDTH), bool)
        vehicles[98:104, 159:162] = True
        eligible = np.array([True, True, True, False, True])
        _, _, valid, inside = targets(camera, (720, 1280), None, points, eligible, vehicles)
        np.testing.assert_array_equal(inside, [True, False, False, False, True])
        np.testing.assert_array_equal(valid, [True, False, False, False, False])

    def test_clear_overrides_legacy_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "route.json").touch()
            self.assertEqual(plan_source(root), "recorded")
            (root / "routes.csv").write_text("frame,route_file\n0,\n")
            self.assertIsNone(plan_source(root))

    def test_drive_roles_and_duplicates(self):
        train, val, test = map(Path, ["x_evaluated", "y_validation", "z_test"])
        self.assertEqual(split([val, train, test]), ([train], val, test))
        for drives in ([val, train], [train, test], [train, val, test, test]):
            with self.assertRaises(ValueError):
                split(drives)


if __name__ == "__main__":
    unittest.main()
