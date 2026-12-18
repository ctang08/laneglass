"""Regression checks for planned-route geometry and sensor availability."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from osm_route import LaneLookup
from planned_route import Navigator, PlannedRoute
from replay_planned import frames


def route(points):
    return PlannedRoute(np.asarray(points) / [111320.0, 111132.0])


class PlannedTests(unittest.TestCase):
    def test_lane_offset_keeps_short_path_from_car_and_holds_at_stop(self):
        n = Navigator(route([(0, 0), (0, 500)]), lane_lookup=Mock(return_value=4))
        n.fix(0, 0, 6 / 111320, 8, 0, 3, 4)
        n.fix(1, 8 / 111132, 10 / 111320, 8, 0, 3, 4)
        n.motion(1, 0, 0)
        self.assertTrue(n.wide_match)
        self.assertEqual(n.status(1), "matched")
        distance, right, _ = n.ahead(1)
        self.assertLessEqual(distance[-1], 25)
        np.testing.assert_allclose(right, 0)
        n.fix(2, 10 / 111132, 12 / 111320, 0, 180, 3, 180)
        n.motion(2, 0, 0)
        self.assertTrue(n.wide_match)
        self.assertEqual(n.status(2), "matched")
        self.assertIsNone(n.ahead(2.5))  # stale IMU
        n.fix(3, 12 / 111132, 7 / 111320, 5, 0, 3, 4)
        n.motion(3, 0, 0)
        self.assertFalse(n.wide_match)
        self.assertGreater(n.ahead(3)[0][-1], 40)

    def test_width_cannot_acquire_a_road_or_cover_up_departures(self):
        r = route([(0, 0), (0, 500)])
        for lanes, offset, course, acc, speed in [
            (0, 10, 0, 3, 8),
            (1, 10, 0, 3, 8),
            (4, 10, 75, 3, 8),
            (4, 10, 0, 3, 0),
            (4, 15, 0, 3, 8),
            (6, 10, 0, 45, 8),
        ]:
            with self.subTest(lanes=lanes, offset=offset, course=course, acc=acc, speed=speed):
                n = Navigator(r, lane_lookup=Mock(return_value=lanes))
                n.fix(0, 0, 10 / 111320, 8, 0, 3, 4)
                self.assertIsNone(n.progress)
                n.fix(1, 0, 6 / 111320, 8, 0, 3, 4)
                n.fix(2, 8 / 111132, offset / 111320, speed, course, 3, acc)
                n.motion(2, 0, 0)
                self.assertEqual(n.status(2), "unmatched")

    def test_wide_road_excludes_forks_and_ramps(self):
        r = route([(0, 0), (0, 40), (0, 500)])
        for kind in ["fork", "off ramp", "merge"]:
            r.geojson["properties"] = {"junctions": [{"vertex": 1, "kind": kind}]}
            lookup = Mock(return_value=6)
            n = Navigator(r, lane_lookup=lookup)
            n.fix(0, 0, 6 / 111320, 8, 0, 3, 4)
            n.fix(1, 8 / 111132, 10 / 111320, 8, 0, 3, 4)
            n.motion(1, 0, 0)
            self.assertEqual(n.status(1), "unmatched")
            lookup.assert_not_called()

    def test_local_lookup_rejects_parallel_roads_ramps_and_uncertain_map(self):
        def edge(x, distance, use="road"):
            kind = dict(classification="motorway", use=use, link=use == "ramp")
            return dict(
                correlated_lon=x / 111320,
                correlated_lat=100 / 111132,
                distance=distance,
                heading=0,
                edge=dict(classification=kind, lane_count=4),
            )

        r = route([(0, 0), (0, 500)])
        lookup = LaneLookup(Path(__file__).parent)
        lookup.engine = Mock()
        main = edge(0, 10)
        for edges, expected in [
            ([main], 4),
            ([main, edge(12, 2)], 0),
            ([main, edge(21, 11)], 0),
            ([edge(0, 10, "ramp")], 0),
            ([], 0),
        ]:
            lookup.engine.locate.return_value = [dict(edges=edges)]
            self.assertEqual(lookup(r, 100 / 111132, 10 / 111320, 0, 100), expected)
        lookup.engine.locate.side_effect = RuntimeError("no coverage")
        self.assertEqual(lookup(r, 100 / 111132, 10 / 111320, 0, 100), 0)

    def test_only_the_plan_changes_at_a_stop(self):
        for sign in (-1, 1):
            n = Navigator(route([(0, 0), (0, 35), (sign * 55, 35)]))
            n.fix(0, 15 / 111132.0, 0, 6, 0, 3, 5)
            n.fix(0.1, 15 / 111132.0, 0, 0, 180, 3, 180)
            n.motion(0.1, 0, 0)
            first = n.ahead(0.1)
            for i in range(1, 15):
                n.fix(i, 18 / 111132.0, 0, 0, 135, 3, 180)
                n.motion(i, 0, 0.05)
            later = n.ahead(14.0)
            np.testing.assert_allclose(first, later)
            self.assertGreater(sign * later[1][-1], 18)
            self.assertAlmostEqual(later[2][-1], 22, delta=4)
            self.assertAlmostEqual(n.progress, 15.0)

    def test_loop_direction_and_progress(self):
        r = route([(0, 0), (0, 80), (3, 80), (3, 0)])
        self.assertAlmostEqual(r.match(0, 20 / 111132.0, np.pi, None)[0], 143, delta=0.1)
        self.assertAlmostEqual(r.match(3 / 111320.0, 20 / 111132.0, 0.0, 19.0)[0], 20, delta=0.1)

    def test_turnaround_does_not_join_opposing_legs(self):
        r = route([(0, 0), (0, 50), (0, 0)])
        s, x, y = r.ahead(30.0, 0.0)
        self.assertLess(s[-1], 20.0)
        self.assertTrue(np.all(np.diff(y) > 0))

    def test_wait_for_course_reject_stale_and_off_route(self):
        n = Navigator(route([(0, 0), (0, 100)]))
        n.fix(0, 0, 0, 0, 123, 4, 180)
        n.motion(0.01, 0, 0)
        self.assertIsNone(n.ahead(0.02))
        n.fix(1, 0, 0, 7, 0, 3, 5)
        n.motion(1, 0, 0)
        self.assertIsNotNone(n.ahead(1))
        self.assertIsNone(n.ahead(1.5))
        n.fix(2, 0, 0.001, 5, 0, 3, 5)
        n.motion(2, 0, 0)
        self.assertIsNone(n.ahead(2))
        n.fix(3, 10 / 111132.0, 0, 5, 0, 3, 5)
        n.motion(3, 0, 0)
        self.assertIsNotNone(n.ahead(3))
        n.motion(6, 0, 0)
        self.assertIsNone(n.ahead(6))

    def test_geojson_axis_order_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "plan.geojson"
            # At 60° latitude, a degree of longitude spans half the equatorial distance.
            line = {"type": "LineString", "coordinates": [[0, 60], [0, 60], [0.001, 60]]}
            for data in [line, {"type": "Feature", "geometry": line}]:
                file.write_text(json.dumps(data))
                r = PlannedRoute.load(file)
                self.assertAlmostEqual(r.length, 55.66, delta=0.2)
                self.assertIsNone(r.ahead(r.length, 0))
        for invalid in [[], [[1, 2], [1, 2]], [[4, 95], [4, 96]], [[0, 0], [1, np.nan]]]:
            with self.assertRaises(ValueError):
                PlannedRoute(invalid)

    def test_receipt_and_measurement_clocks_both_gate_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)

            def write(name, fields, rows):
                with (drive / name).open("w", newline="") as stream:
                    csv.writer(stream).writerows([fields.split(), *rows])

            write(
                "timestamps.csv",
                "frame elapsed_ns uptime_ns phone_unix_ns",
                [[i, t, t, t] for i, t in enumerate([0, 100000000, 200000000, 300000000])],
            )
            # A late fix measured at 50 ms, then a fix received before its phone timestamp.
            write(
                "gps.csv",
                "elapsed_ns timestamp_ms latitude longitude speed_m_s course_deg "
                "horizontal_accuracy_m course_accuracy_deg",
                [
                    [0, 0, 0, 0, 5, 0, 3, 5],
                    [150000000, 50, 0, 0, 8, 0, 3, 5],
                    [160000000, 250, 0, 0, 11, 0, 3, 5],
                ],
            )
            write(
                "imu.csv",
                "elapsed_ns uptime_ns accel_z_m_s2 gyro_x_rad_s gyro_y_rad_s "
                "gyro_z_rad_s gravity_x_m_s2 gravity_y_m_s2 gravity_z_m_s2",
                [[t, t, 0, 0, 0, 0, 0, 0, 9.81] for t in [0, 100000000, 200000000, 300000000]],
            )
            n = Navigator(route([(0, 0), (0, 100)]))
            self.assertEqual([n.speed for _ in frames(drive, n)], [5, 5, 8, 11])


if __name__ == "__main__":
    unittest.main()
