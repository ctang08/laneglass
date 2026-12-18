"""Offline adapter and comparison checks without recordings or downloaded weights."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

if find_spec("torch"):
    import torch
    from replay_navigation import Camera

    from .compare_lane_fuse import Comparison, paired_scores, reference_split
    from .lane_features import RouteEncoder, decode_lines, route_input
    from .lane_fuse import LaneFuse, ground_samples, line_maps
    from .ribbon_net import RibbonNet, sample
    from .train_ribbon import loss


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class LaneFuseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        s = np.arange(0, 75.25, 0.25)
        self.path = (s, s * 0, s)

    def test_planner_axes_padding_and_displacements(self):
        s = np.arange(20)
        tokens = route_input((s, s * 0.6, s * 0.8))
        self.assertEqual(tokens.shape, (25, 20, 4))
        np.testing.assert_allclose(tokens[0, 0], [-0.5, 0, 0.04, -0.03])
        np.testing.assert_allclose(tokens[0, -1], [0.26, -0.57, 0, 0])
        self.assertFalse(tokens[1:].any())
        batch = torch.tensor(np.stack([tokens, tokens * 0]))
        out = RouteEncoder()(batch)
        self.assertEqual(out.shape, (2, 192))
        self.assertTrue(out[0].any())
        self.assertFalse(out[1].any())

    def test_four_lane_slots_and_gaps(self):
        row, col = np.zeros((1, 100, 56, 4)), np.zeros((1, 100, 41, 4))
        row[0, 49, :, 1] = 10
        col[0, 40, :, 3] = 10
        er, ec = row[:, :2].copy(), col[:, :2].copy()
        er[0, 1, :, 1] = 8
        er[0, 1, 21:33, 1] = 0
        ec[0, 1, :, 3] = 8
        lines = decode_lines(row, col, er, ec)
        np.testing.assert_allclose(lines[1, 0, :2], [0.5, 160 / 720])
        np.testing.assert_allclose(lines[3, 20, :2], [0.5, 40.5 / 99])
        self.assertFalse(lines[[0, 2]].any())
        raster = line_maps(lines)
        self.assertGreater(raster[50, 160, 1], 0.9)
        self.assertEqual(raster[110, 160, 1], 0)

    def test_coverage_separate_from_vehicle_and_route_end(self):
        camera = Camera(yaw_left_deg=0, pitch_up_deg=0)
        path = tuple(x[:41] for x in self.path)
        samples = ground_samples(
            path,
            camera,
            np.zeros((4, 56, 3)),
            np.full((90, 160, 3), 255, np.uint8),
            np.ones((2, 180, 320), np.uint8),
            np.ones((180, 320), np.uint8),
        )
        self.assertEqual(samples.shape, (85, 13))
        np.testing.assert_allclose(samples[8, -4:], [0, 0.2, 1, 1])
        self.assertFalse(samples[34:, -2].any())

    def inputs(self):
        nodes = torch.zeros(2, 15, 8)
        nodes[:, :, 2] = nodes[:, :, 7] = 1
        nodes[:, -1, 7] = 0
        ground = torch.rand(2, 85, 13)
        ground[:, :, -2:] = torch.tensor([1.0, 0.0])
        ground[1, :, -1] = 1
        return (nodes, torch.zeros(2, 15, 6, 5), torch.randn(2, 192), torch.randn(2, 24, 3), ground)

    def test_shared_angle_limits_frozen_motion_and_masked_attention(self):
        old = RibbonNet()
        model = LaneFuse(old.imu).eval()
        inp = self.inputs()
        self.assertFalse(model(*inp).any())
        with torch.no_grad():
            model.head[-1].weight.normal_(std=0.1)
        delta = model(*inp)
        self.assertTrue(torch.isfinite(delta).all())
        self.assertTrue((delta.abs() <= 0.085).all())
        self.assertFalse(delta[:, -1].any())
        changed = inp[-1].clone()
        changed[:, :, :-2] = 0
        alt = model(*inp[:-1], changed)
        torch.testing.assert_close(delta[1], alt[1])
        self.assertFalse(torch.equal(delta[0], alt[0]))
        loss(model, (*inp, torch.ones(2, 15, 2), inp[0][:, :, 7], torch.ones(2))).backward()
        self.assertFalse(any(p.requires_grad for p in model.imu.parameters()))
        self.assertTrue(all(p.requires_grad for p in old.imu.parameters()))
        for part in (model.graph, model.route, model.attend, model.gate):
            self.assertGreater(sum(p.grad.abs().sum() for p in part.parameters()), 0)

    def test_paired_scoring_excludes_invalid_targets(self):
        nodes, arms, route, motion, ground = self.inputs()
        old = RibbonNet()
        new = LaneFuse(old.imu)
        target = torch.tensor(np.stack([sample(self.path)] * 2)).float()
        valid = nodes[:, :, 7].clone()
        valid[0, 2:] = 0
        target[0, 2:] = 900
        labels = (target, valid, torch.ones(2))
        original = (nodes, arms, torch.zeros(2, 4, 54, 96), motion, *labels)
        fusion = (nodes, arms, route, motion, ground, *labels)
        batch = Comparison(
            original, fusion, [self.path] * 2, np.array([12, 24]), np.array([0.4, 0.8])
        )
        with tempfile.TemporaryDirectory() as tmp:
            report = paired_scores(batch, old, new, Path(tmp))
            for name in ("ribbon_net", "lane_fuse"):
                self.assertEqual(report[name]["5-45m"]["pairs"], 11)
                self.assertEqual(report[name]["5-45m"]["network_m"], 0)
            with np.load(Path(tmp) / "predictions.npz") as archive:
                np.testing.assert_array_equal(archive["frame"], batch.frames)
                np.testing.assert_array_equal(archive["valid"], valid.numpy())
                np.testing.assert_array_equal(archive["fusion"], archive["ribbon"])

    def test_disallow_split_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "reference.pt"
            torch.save(dict(train=["a"], validation="b", epoch=1), ref)
            metadata = dict(
                train_drives=["a"], validation={"drive": "b"}, test={"drive": "a"}, epoch=1
            )
            ref.with_suffix(".json").write_text(json.dumps(metadata))
            with patch("nn.compare_lane_fuse.resolve_drive", side_effect=Path):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    reference_split(ref)
