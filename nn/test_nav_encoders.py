"""Synthetic checks for the navigation comparison. No assets required."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from .compare_nav_encoders import HEAD_TO_HEAD, SEEDS, summarize, variant
    from .ribbon_net import RibbonNet


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class EncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        torch.set_num_threads(1)
        self.reference = RibbonNet()

    def test_shared_initialization_and_random_stream(self):
        def build(name):
            torch.manual_seed(42)
            model = variant(self.reference, name)
            return model.state_dict(), torch.get_rng_state()

        graph, rng = build("roadgraph")
        planner, other_rng = build("planner")
        self.assertTrue(torch.equal(rng, other_rng))
        for key, value in graph.items():
            if not key.startswith("graph."):
                self.assertTrue(torch.equal(value, planner[key]), key)
        self.assertFalse(any(k.startswith("route.") for k in graph))
        self.assertFalse(any(k.startswith("graph.") for k in planner))

    def test_isolated_encoders_and_distinct_distances(self):
        nodes = torch.zeros(2, 15, 8)
        nodes[:, :, 2] = nodes[:, :, 7] = 1
        nodes[:, -1, 7] = 0
        arms = torch.zeros(2, 15, 6, 5)
        route, motion = torch.randn(2, 192), torch.randn(2, 24, 3)
        ground = torch.rand(2, 85, 13)
        ground[..., -2:] = torch.tensor([1.0, 0.0])
        for name in HEAD_TO_HEAD:
            model = variant(self.reference, name).eval()
            with torch.no_grad():
                # A newly initialized LaneFuse always returns zero angles.
                model.head[-1].weight.normal_(std=0.1)
                result = model(nodes, arms, route, motion, ground)
                change_arms = model(nodes, torch.ones_like(arms), route, motion, ground)
                change_route = model(nodes, arms, -route, motion, ground)
            self.assertFalse(result[:, -1].any())
            self.assertGreater(result[0, :-1].std().item(), 0)
            self.assertEqual(torch.equal(result, change_arms), name == "planner")
            self.assertEqual(torch.equal(result, change_route), name == "roadgraph")
            self.assertFalse(any(p.requires_grad for p in model.imu.parameters()))

    def test_paired_differences_match_seeds_even_in_reverse_order(self):
        rows = []
        for name in HEAD_TO_HEAD:
            for seed in SEEDS if name == "roadgraph" else reversed(SEEDS):
                error = seed + (0 if name == "roadgraph" else (seed - 44) / 4)
                scores = {"5-45m": {"network_m": error}}
                rows.append(dict(seed=seed, name=name, test=scores, validation=scores))
        summary = summarize(rows, HEAD_TO_HEAD)
        result = summary["relative_to_roadgraph"]["test_5-45m"]["planner"]
        self.assertEqual(result["wins"], 2)
        self.assertEqual(result["deltas_m"], [-0.5, -0.25, 0, 0.25, 0.5])
        self.assertNotIn("test_turns_5-45m", summary["by_model"]["planner"])
