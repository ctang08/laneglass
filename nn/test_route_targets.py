"""Check the same route labels reach preparation and the trainer."""

import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drive_paths import CAPTURES, PREDICTIONS, drive_id, resolve_drive
from trajectory import Trajectory

if find_spec("torch"):
    from .prepare_drive import samples
    from .ribbon_vision import STRIDE
    from .train_ribbon import examples


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class RouteLabels(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.drive = root / "drive_example"
        self.drive.mkdir()
        self.labels = root / "labels" / self.drive.name
        self.labels.mkdir(parents=True)
        self.enterContext(patch("nn.prepare_drive.CAPTURES", root))
        self.frames = np.arange(360)
        s = self.frames.astype(float)
        truth = Trajectory(s / 30, s * 0, np.stack([s * 0, s], 1), s, s >= 0, 0.0)
        self.enterContext(patch.object(Trajectory, "load", return_value=truth))

        def sensors(drive, nav):
            for i, t in enumerate(truth.time):
                nav.motion(t, 0, 0)
                nav.fix(t, i / 111132, 0, 30, 0, 2, 1)
                yield i, t

        self.enterContext(patch("nn.route_targets.frames", sensors))
        (self.drive / "route.json").write_text(
            json.dumps(dict(type="LineString", coordinates=[[0, 0], [0, 0.01]]))
        )
        with (self.drive / "timestamps.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "sequence", "uptime_ns"])
            writer.writerows((i, i, i * 33333333) for i in self.frames)

    def recording(self, changes, *, wide=(), unmatched=()):
        with (self.drive / "routes.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "uptime_ns", "revision", "route_file"])
            for i, (rev, filename) in changes.items():
                writer.writerow([i, i * 33333333, rev, filename])
        with (self.drive / "observations.jsonl").open("w") as stream:
            for i in range(len(self.frames)):
                if i in changes:
                    rev, filename = changes[i]
                status = "matched" if filename and i not in unmatched else "unmatched"
                row = dict(
                    frame=i,
                    sequence=i,
                    uptime_ns=i * 33333333,
                    revision=rev,
                    match=dict(status=status, wide=i in wide),
                    map_lanes={},
                    lane_estimate=None,
                    paint=None,
                    lens=None,
                )
                stream.write(json.dumps(row) + "\n")

    def compare(self):
        data, _ = samples(self.drive, {"boxes": np.zeros((len(self.frames[::STRIDE]), 1, 5))})
        trained = np.zeros_like(data["route_target_valid"])
        for i, nodes, arms, motion, xy, _, _, _, valid in examples(self.drive):
            k = i // STRIDE
            trained[k] = valid
            for name, value in zip(
                ("nodes", "arms", "motion", "driven_xy"), (nodes, arms, motion, xy)
            ):
                np.testing.assert_array_equal(data[name][k], value)
        np.testing.assert_array_equal(data["route_target_valid"], trained)
        return data

    def test_wrong_branch_still_matched_and_short_targets_survive(self):
        self.recording({0: (1, "route.json")})
        event = dict(
            drive=self.drive.name, revision=1, start_frame=60, end_frame=155, exclude_from_frame=73
        )
        (self.labels / "events.jsonl").write_text(json.dumps(event))
        data = self.compare()
        # Even a sample before the annotated interval can look into that interval.
        self.assertTrue(data["matched"].all())
        self.assertTrue(data["driven_valid"][6].all())
        self.assertTrue(data["review_excluded"][6].all())
        np.testing.assert_array_equal(
            data["route_target_valid"][[0, 5, 6, 12, 13]].sum(1), [14, 2, 0, 0, 15]
        )

    def test_clear_and_reroute_do_not_bridge_plans(self):
        self.recording(
            {0: (1, "route.json"), 120: (2, ""), 144: (3, "route.json"), 252: (4, "route.json")}
        )
        data = self.compare()
        np.testing.assert_array_equal(
            data["route_target_valid"][[0, 5, 10, 12, 16, 20, 21]].sum(1),
            [12, 0, 0, 9, 0, 0, 15],
        )
        self.assertFalse(data["route_previous_valid"][[10, 12, 21]].any())
        self.assertTrue(data["driven_valid"][10].all())

    def test_live_log_veto_between_samples_and_on_sample(self):
        self.recording({0: (1, "route.json")}, wide=[119], unmatched=[228])
        data = self.compare()
        self.assertEqual(data["route_target_valid"][0].sum(), 11)
        self.assertFalse(data["route_previous_valid"][10])
        self.assertFalse(data["route_target_valid"][19].any())
        self.assertTrue(data["driven_valid"][19].all())

    def test_reject_stale_or_cross_revision_review(self):
        self.recording({0: (1, "route.json"), 120: (2, "route.json")})
        event = dict(
            drive=self.drive.name, revision=1, start_frame=60, end_frame=119, exclude_from_frame=60
        )
        for update in (dict(drive="different"), dict(end_frame=120), dict(exclude_from_frame=10)):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "frame range"):
                (self.labels / "events.jsonl").write_text(json.dumps(event | update))
                list(examples(self.drive))


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class LocalRegression(unittest.TestCase):
    def test_missed_exit_and_fork_masks(self):
        # Recording names contain private timestamps. Keep them with the labels.
        manifest = CAPTURES / "labels" / "route_regression.json"
        if not manifest.is_file():
            self.skipTest("Local route regression recordings are not configured")
        recordings = json.loads(manifest.read_text())
        for case, expected in [("missed_exit", 179), ("fork", 242)]:
            with self.subTest(case=case):
                try:
                    drive = resolve_drive(recordings[case])
                except FileNotFoundError:
                    self.skipTest("Local development recording unavailable")
                cache = PREDICTIONS / drive_id(drive) / "samples.npz"
                if not cache.exists():
                    self.skipTest("Prepare the local development recordings first")
                with np.load(cache) as data:
                    masks = data["route_target_valid"]
                    trained = np.zeros_like(masks)
                    for i, *_, valid in examples(drive):
                        trained[i // STRIDE] = valid
                    np.testing.assert_array_equal(
                        data["frame"][masks.any(1)], data["frame"][trained.any(1)]
                    )
                    np.testing.assert_array_equal(masks, trained)
                    self.assertEqual(int(trained.any(1).sum()), expected)
                    if case == "missed_exit":
                        rows = np.array([2112, 2136, 2160, 2184]) // STRIDE
                        np.testing.assert_array_equal(masks[rows].sum(1) * 5, [50, 25, 5, 0])
                        self.assertTrue(data["driven_valid"][rows[-1]].all())
