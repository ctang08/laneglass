"""Geometry, input timing and encoder isolation checks for the BEV experiment."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

if find_spec("torch"):
    import torch

    from replay_navigation import Camera

    from .compare_ipm import PLAN, overlay, plans_for
    from .ipm import GroundGrid, IPMEncoder
    from .preview_ipm import bird_view, frame_cameras, with_gravity


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class TestIPM(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(height_m=1, horizontal_fov_deg=90, pitch_up_deg=0, yaw_left_deg=0)
        self.ground = GroundGrid(width_m=5, forward_m=6, pixels_per_m=1)

    def test_metric_cell_centres_and_axes(self):
        # Source pixels encode their own coordinates. A level camera with f=50
        # maps (right=1, forward=2.5) to (u=70, v=60) on a 100 x 80 image.
        y, x = np.indices((80, 100), dtype=np.uint8)
        image = np.stack((x, y, x * 0), axis=-1)
        bev = bird_view(image, self.camera, self.ground)
        self.assertEqual(bev.shape, (6, 5, 4))
        np.testing.assert_array_equal(bev[3, 3], [70, 60, 0, 255])
        np.testing.assert_array_equal(bev[3, 1], [30, 60, 0, 255])
        self.assertLess(bev[0, 2, 1], bev[3, 2, 1])
        self.assertFalse(bev[-1].any())  # near blind region

        custom = bird_view(image, self.camera, self.ground, [40, 30, 44, 32])
        np.testing.assert_array_equal(custom[3, 3], [60, 44, 0, 255])
        with self.assertRaises(ValueError):
            self.ground.sampling_grid(self.camera, image.shape, [40, 30, 44, 200])

    def test_grid_matches_ribbon_projection_for_rotated_mount(self):
        camera = Camera(yaw_left_deg=7, roll_deg=3, pitch_up_deg=-4)
        shape = (720, 1280, 3)
        grid = GroundGrid(20, 25, 10).sampling_grid(camera, shape)
        pixels = (grid[99, 120].numpy() + 1) * [640, 360] - 0.5
        expected, _, _ = camera.project(shape, np.array([2.05]), np.array([15.05]))
        np.testing.assert_allclose(pixels, expected[0], atol=0.0001)
        self.assertTrue((grid[-1, 0].abs() > 1).all())
        self.assertTrue((grid[-1, -1].abs() > 1).all())

    def test_route_uses_the_same_metric_cell_centres(self):
        grid = GroundGrid(20, 25, 10)
        np.testing.assert_allclose(grid.pixels(2.05, 15.05), [120, 99])
        np.testing.assert_allclose(grid.pixels(0, 0), [99.5, 249.5])
        image = np.zeros((250, 200, 4), np.uint8)
        image[20:220, :, 3] = 255
        image[90:110, :, 3] = 0
        original = image.copy()
        s = np.arange(0, 25, 0.25)
        plan = overlay(image, grid, (s, np.minimum(s / 4, 2.05), s), PLAN)
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(plan[:, :, 3], image[:, :, 3])
        self.assertFalse(plan[image[:, :, 3] == 0].any())
        np.testing.assert_array_equal(plan[80, 120, :3], PLAN)
        self.assertFalse(plan[80, 80, :3].any())
        np.testing.assert_array_equal(overlay(image, grid, None, PLAN), original)

    def test_explicit_route_clears_and_reroutes_override_legacy_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)
            (drive / "route.json").write_text(
                '{"type":"LineString","coordinates":[[0,0],[0,0.001]]}'
            )
            (drive / "route_2.json").write_text(
                '{"type":"LineString","coordinates":[[0,0],[0.001,0]]}'
            )
            (drive / "routes.csv").write_text(
                "frame,route_file\n0,\n12,route.json\n60,\n72,route_2.json\n"
            )
            plans, source = plans_for(drive)
            self.assertEqual(source, "Recorded plan")
            self.assertIsNone(plans[0])
            self.assertIsNone(plans[60])
            self.assertAlmostEqual(plans[12].bearing[0], 0)
            self.assertAlmostEqual(plans[72].bearing[0], np.pi / 2)

    def test_coverage_is_independent_of_rgb_and_batch_pose(self):
        frames = torch.zeros(2, 3, 80, 100)
        grid = self.ground.sampling_grid(self.camera, (80, 100))
        both = IPMEncoder.project(frames, grid)
        self.assertTrue(torch.equal(both[0], both[1]))
        self.assertEqual(both[0, 3, 3, 2].item(), 1)
        self.assertFalse(both[:, :3].any())
        separate = IPMEncoder.project(frames, torch.stack((grid, torch.full_like(grid, 2))))
        self.assertTrue(torch.equal(separate[0], both[0]))
        self.assertFalse(separate[1].any())

    def test_trainable_embedding_preserves_gradients(self):
        encoder = IPMEncoder()
        frames = torch.rand(2, 3, 80, 100, requires_grad=True)
        grid = GroundGrid(8, 10, 8).sampling_grid(self.camera, (80, 100))
        result = encoder(frames, grid)
        self.assertEqual(tuple(result.shape), (2, 24))
        result.square().sum().backward()
        self.assertGreater(frames.grad.abs().sum().item(), 0)
        self.assertGreater(encoder.features[0].weight.grad.abs().sum().item(), 0)

    def test_gravity_uses_only_fresh_available_readings(self):
        t = 2_000_000_000
        stamp = dict(uptime_ns=t, elapsed_ns=t)
        imu = np.array(
            [
                [0, 0, -9.7, -1, -1],  # too old
                [t - 1, t - 1, -9.7, 0.3, 0.5],
                [t, t + 1, -9.7, -3, -3],  # not yet received
                [t + 1, t, -9.7, -3, -3],  # future sample
            ]
        )
        pose = with_gravity(self.camera, imu, stamp)
        self.assertAlmostEqual(pose.roll_deg, np.degrees(np.arctan2(0.3, 9.7)))
        self.assertGreater(pose.pitch_up_deg, 0)
        self.assertIs(with_gravity(self.camera, imu[:1], stamp), self.camera)

    def test_lens_alignment_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)
            (drive / "timestamps.csv").write_text(
                "frame,sequence,uptime_ns,elapsed_ns\n0,7,120,40\n"
            )
            log = drive / "observations.jsonl"
            lens = [80, 75, 49, 39]
            row = dict(frame=0, sequence=7, uptime_ns=120, lens=dict(intrinsics_px=lens))
            log.write_text(json.dumps(row))
            shape = (80, 100)
            self.assertEqual(next(frame_cameras(drive, [0], shape))[-1], lens)
            row["calibration"] = dict(state="ready", mount=dict(height_m=1.62))
            log.write_text(json.dumps(row))
            _, _, pose, source, values = next(frame_cameras(drive, [0], shape))
            self.assertEqual((pose.height_m, source, values), (1.62, "live_auto", lens))
            log.write_text(json.dumps({**row, "sequence": 8}))
            with self.assertRaisesRegex(ValueError, "out of sync"):
                next(frame_cameras(drive, [0], shape))
            mount = drive / "mount.json"
            mount.write_text('{"pitch_up_deg": -2}')
            _, _, pose, source, lens = next(frame_cameras(drive, [0], shape, mount))
            self.assertEqual((pose.pitch_up_deg, source, lens), (-2, "mount", None))
