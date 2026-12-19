"""Test synchronized USB recording without a camera or real destination."""

import csv
import json
import time
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

from live_navigation import Camera, PhoneFrame, Renderer, Snapshot, recording
from planned_route import PlannedRoute
from replay_planned import recorded_cameras, recorded_routes
from test_live_navigation import gps, imu, route


def snapshot(i, plan=None, revision=0, portrait=False):
    shape = (640, 360) if portrait else (360, 640)
    jpeg = cv2.imencode(".jpg", np.zeros((*shape, 3), np.uint8))[1].tobytes()
    ns = i * 33_333_333
    frame = PhoneFrame(jpeg, i + 3, ns, 1000000000 + ns)
    ahead = plan.ahead(0.0, 0.0) if plan else None
    return Snapshot(
        frame, "Test", 0.0, 0.0, ahead, revision, time.monotonic(), plan.geojson if plan else None
    )


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class LiveRecordingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.latest = deque(maxlen=1)
        self.writer = recording(Renderer(Camera(), True), self.latest, self.root)

    def test_all_frames_saved_across_route_changes_and_disconnect(self):
        left, right = route(-1), route(1)
        with self.assertRaisesRegex(RuntimeError, "disconnected"), self.writer as write:
            write(10, gps())
            write(15, imu(1))
            for i, (plan, revision) in enumerate(
                [(None, 1), (left, 1), (left, 1), (None, 2), (None, 3), (right, 3)]
            ):
                write(20 + i * 10, snapshot(i, plan, revision))
            write(80, imu(2))
            raise RuntimeError("disconnected")
        (folder,) = self.root.iterdir()
        self.assertEqual(len(self.latest), 1)
        self.assertIn("REC", self.latest[0].status)
        changes = rows(folder / "routes.csv")
        self.assertEqual(
            [(r["frame"], r["route_file"]) for r in changes],
            [("0", ""), ("1", "route.json"), ("3", ""), ("4", ""), ("5", "route_2.json")],
        )
        for name, expected in [("route.json", left), ("route_2.json", right)]:
            np.testing.assert_allclose(PlannedRoute.load(folder / name).xy, expected.xy)
        stamps = rows(folder / "timestamps.csv")
        self.assertEqual([int(r["sequence"]) for r in stamps], list(range(3, 9)))
        self.assertEqual(int(stamps[-1]["uptime_ns"]), 5 * 33_333_333)
        poses = rows(folder / "imu.csv")
        fixes = rows(folder / "gps.csv")
        self.assertEqual((len(poses), len(fixes)), (2, 1))
        self.assertEqual(
            len({int(r["unix_ns"]) - int(r["elapsed_ns"]) for r in poses + fixes + stamps}), 1
        )
        for name in ("video.mp4", "preview.mp4"):
            cap = cv2.VideoCapture(str(folder / name))
            try:
                for i in range(6):
                    ok, image = cap.read()
                    self.assertTrue(ok)
                    if name == "video.mp4":
                        self.assertLess(image.max(), 10)
                    elif i == 2:
                        self.assertGreater(image[100:-50, :, 0].max(), 150)
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()

    def test_portrait_waits_then_interrupt_flushes_without_route(self):
        with self.assertRaises(KeyboardInterrupt), self.writer as write:
            write(10, snapshot(0, portrait=True))
            write(20, snapshot(1))
            raise KeyboardInterrupt
        (folder,) = self.root.iterdir()
        self.assertFalse((folder / "route.json").exists())
        self.assertEqual([r["sequence"] for r in rows(folder / "timestamps.csv")], ["4"])
        self.assertTrue((folder / "preview.mp4").stat().st_size > 0)

    def test_no_capture_before_landscape(self):
        with self.writer as write:
            write(1, gps())
            write(2, snapshot(0, portrait=True))
        self.assertFalse(list(self.root.iterdir()))

    def test_replay_uses_mount_only_on_ready_frames_and_checks_timestamps(self):
        pose = Camera(height_m=1.59)
        lens = [442, 441, 321, 180]
        calibration = Mock()
        calibration.update.side_effect = [None, (pose, lens)]
        calibration.report.side_effect = [
            dict(state="collecting", suitable_s=19, reason=""),
            dict(state="ready", mount=vars(pose)),
        ]
        render = Renderer(Camera(), True, calibration=calibration)
        with recording(render, self.latest, self.root) as write:
            for i in range(2):
                snap = snapshot(i, route())
                snap.lens = dict(intrinsics_px=lens, rotation_deg=0)
                write(100 + i, snap)
        (folder,) = self.root.iterdir()
        args = folder, Camera(), (640, 360), 2
        self.assertEqual(list(recorded_cameras(*args)), [(None, None), (pose, lens)])
        self.assertEqual(list(recorded_cameras(*args, override=True)), [(Camera(), None)] * 2)
        log = folder / "observations.jsonl"
        records = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertFalse(records[0]["ribbon_drawn"])
        self.assertTrue(records[1]["ribbon_drawn"])
        records[1]["uptime_ns"] += 1
        log.write_text("\n".join(map(json.dumps, records)))
        with self.assertRaisesRegex(ValueError, "out of sync"):
            list(recorded_cameras(*args))

    def test_automatic_change_writes_new_geometry_without_a_blank_frame(self):
        with self.writer as write:
            write(10, snapshot(0, route(), 1))
            write(20, snapshot(1, route(-1), 2))
        (folder,) = self.root.iterdir()
        history = rows(folder / "routes.csv")
        self.assertEqual([r["route_file"] for r in history], ["route.json", "route_2.json"])
        self.assertEqual([r["frame"] for r in history], ["0", "1"])
        plans = recorded_routes(folder, lambda root, name: PlannedRoute.load(root / name))
        self.assertEqual(list(plans), [0, 1])
        self.assertLess(plans[1].xy[-1, 0], 0)
        np.testing.assert_allclose(PlannedRoute.load(folder / "route.json").xy, route().xy)
        np.testing.assert_allclose(PlannedRoute.load(folder / "route_2.json").xy, route(-1).xy)

    def test_disk_guard_propagates_from_worker(self):
        with patch("record_drive.shutil.disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaisesRegex(RuntimeError, "disk space"), self.writer as write:
                write(1, snapshot(0))


if __name__ == "__main__":
    unittest.main()
