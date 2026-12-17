"""Synthetic checks for multimodal encoding, route semantics and occlusion."""

import unittest
from importlib.util import find_spec

import numpy as np

from osm_route import junctions
from planned_route import PlannedRoute

from .ribbon_vision import vehicles

if find_spec("torch"):
    import torch

    from replay_navigation import Camera

    from .ribbon_net import (
        DISTANCES,
        MotionNavigator,
        RibbonNet,
        apply_delta,
        camera_with_tilt,
        corrected,
        graph,
        sample,
    )
    from .ribbon_predict import Occlusion


class Features(unittest.TestCase):
    def test_junction_offsets_and_choices(self):
        def leg(last):
            return {
                "steps": [
                    {
                        "maneuver": {"type": "fork", "modifier": "slight right"},
                        "intersections": [
                            {
                                "in": 2,
                                "out": 1,
                                "entry": [True, True, False],
                                "bearings": [320, 28, 180],
                                "geometry_index": 2,
                            }
                        ],
                    },
                    {"maneuver": {"type": "arrive"}, "intersections": [{"geometry_index": last}]},
                ]
            }

        items = junctions({"legs": [leg(6), leg(7)]})
        self.assertEqual([j["vertex"] for j in items], [2, 8])
        self.assertEqual(items[0]["outgoing"], 1)

    def test_letterbox_and_detection_confidence(self):
        det = np.array([[320.0, 320.0, 80.0, 40.0, 0.9, 0.9], [50, 150, 30, 40, 0.1, 0.9]])
        mask = vehicles(det, (0, 140, 640, 360))
        self.assertEqual(mask[180, 320], 255)
        self.assertEqual(mask[10, 50], 0)
        self.assertEqual(mask[320, 320], 0)


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class RibbonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_heading_changes_and_arms(self):
        for kind, word, col in [("merge", "MERGE", 6), ("fork", "KEEP", 5), ("turn", "TURN", 4)]:
            for sign, side in [(-1, "left"), (1, "right")]:
                r = PlannedRoute([[0, 0], [0, 0.00024], [sign * 0.001, 0.00024]])
                r.geojson["properties"] = {
                    "junctions": [
                        dict(
                            vertex=1,
                            bearings=[90, 180, 270],
                            allowed=[True, False, True],
                            incoming=1,
                            outgoing=0 if sign > 0 else 2,
                            kind=kind,
                            modifier=side,
                        )
                    ]
                }
                path = r.ahead(0.0, 0.0, 75.25)
                nodes, arms, hint = graph(r, 0.0, 0.0, path)
                self.assertIn(word + " " + side.upper(), hint)
                self.assertEqual(nodes[5, col], sign)
                self.assertAlmostEqual(arms[5, 0, 0], sign)
                self.assertEqual(arms[5, 0, 2], 1.0)
                self.assertEqual(arms[5, 1, 2], 0.0)
                self.assertGreater(sign * path[1][-1], 20)

    def test_imu_is_causal_and_expires(self):
        n = MotionNavigator()
        n.motion(1.0, 0.5, 2.0)
        n.motion(2.0, -0.2, 0.0)
        np.testing.assert_allclose(n.window(1.0)[-1], [0.5, 0.5, 0])
        self.assertFalse(n.window(4.0).any())

    def test_distance_labels_stop_before_deviation_and_resume_after_change(self):
        from types import SimpleNamespace

        from .train_ribbon import trusted_distances

        truth = SimpleNamespace(time=np.arange(30.0), distance=10 * np.arange(30.0))
        masks = trusted_distances(truth, [3, 7, 9, 10, 18, 20], [10, 20])
        # At t=3 the plan is replaced in 70 m. Keep only the first 50 m.
        np.testing.assert_array_equal(masks.sum(axis=1), [10, 2, 0, 15, 0, 15])
        truth.distance = 2 * np.arange(30.0)
        self.assertEqual(trusted_distances(truth, [0], [10]).sum(), 1)
        self.assertTrue(trusted_distances(truth, [0], []).all())

    def test_pitch_is_filtered_bounded_and_expires(self):
        nav = MotionNavigator()
        camera = Camera()
        self.assertIs(camera_with_tilt(camera, nav.pitch()), camera)
        nav.motion(0.0, 0.0, 0.0, -4.903325)
        self.assertAlmostEqual(nav.pitch(), -30.0)
        self.assertEqual(
            camera_with_tilt(camera, nav.pitch()).pitch_up_deg, camera.pitch_up_deg - 5.0
        )
        nav.motion(1.0, 0.0, 0.0, 4.903325)
        self.assertAlmostEqual(nav.pitch(), 0.0)
        nav.motion(2.0, 0.0, 0.0, float("nan"))
        self.assertAlmostEqual(nav.pitch(), 30.0)
        nav.motion(3.0, 0.0, 0.0)
        self.assertIsNone(nav.pitch())

    def test_zero_initial_residual_and_gradient_to_each_encoder(self):
        r = PlannedRoute([[0, 0], [0, 0.001]])
        path = r.ahead(0.0, 0.0, 75.25)
        nodes, arms, _ = graph(r, 0.0, 0.0, path)
        n = torch.from_numpy(nodes)[None]
        x = (n, torch.from_numpy(arms)[None], torch.rand(1, 4, 54, 96), torch.rand(1, 24, 3))
        model = RibbonNet().eval()
        delta = model(*x)
        self.assertFalse(delta.any())
        np.testing.assert_allclose(corrected(n, delta).detach()[0], sample(path), atol=1e-4)
        np.testing.assert_allclose(apply_delta(path, np.zeros(len(DISTANCES))), path, atol=1e-4)
        torch.nn.init.constant_(model.head[-1].weight, 0.02)
        model(*x).sum().backward()
        for encoder in (model.graph, model.visual, model.imu):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in encoder.parameters()), 0.0)

    def test_box_hides_ribbon(self):
        mask = np.zeros((180, 320), np.uint8)
        mask[60:120, 130:190] = 255
        image = np.zeros((360, 640, 3), np.uint8)
        visible = Occlusion().visible(image, mask * 0, mask)
        self.assertFalse(visible[90, 160])
        self.assertEqual(visible[40, 25], 255)
