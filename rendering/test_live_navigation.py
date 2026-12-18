"""Exercise the live USB path without a phone, window, or routing graph."""

import json
import math
import socket
import unittest
from concurrent.futures import Future
from contextlib import closing, nullcontext
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from live_navigation import (
    COURSE,
    WAITING,
    Camera,
    LiveSession,
    PhoneFrame,
    draw,
    local_route,
    usb_packets,
)
from osm_route import RoadCoverageError
from planned_route import PlannedRoute


def packet(kind, **fields):
    return json.dumps(dict(type=kind, version=1, **fields)).encode() + b"\n"


def point(lon=0.001):
    return packet("destination", point={"latitude": 0.0002, "longitude": lon})


def gps(ms=0, speed=6):
    return packet(
        "gps",
        latitude=0,
        longitude=0,
        timestamp_ms=ms,
        sequence=ms,
        horizontal_accuracy_m=4,
        speed_m_s=speed,
        course_deg=0,
        course_accuracy_deg=8,
    )


def imu(ms, rate=0.1):
    return packet(
        "imu",
        sequence=ms,
        session="00000000-0000-0000-0000-000000000000",
        phone_unix_ns=ms * 10**6,
        uptime_ns=ms * 10**6,
        acceleration_m_s2=[0, 0, 0],
        gravity_m_s2=[0, 0, 9.81],
        rotation_rad_s=[0, 0, rate],
        quaternion_xyzw=[0, 0, 0, 1],
    )


def frame(ms):
    return PhoneFrame(b"", ms, ms * 10**6, ms * 10**6)


def route(sign=1):
    return PlannedRoute([[0, 0], [0, 0.0002], [0.001 * sign, 0.0002]])


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.pending = []

        def submit(origin, target):
            self.assertEqual(origin, (0, 0))
            self.assertEqual(target[0], 0.0002)
            future = Future()
            future.set_running_or_notify_cancel()
            self.pending.append(future)
            return future

        self.session = LiveSession(submit)

    def test_handshake_and_split_stream(self):
        data = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
        wire = point() + imu(0) + gps() + f"@jpeg {len(data)} 1 0 0\n".encode() + data
        proxy = Mock()
        proxy.poll.return_value = None
        stream = Mock(recv=Mock(side_effect=[wire[:5], wire[5:-128], wire[-128:]]))
        with patch.object(socket, "create_connection", return_value=nullcontext(stream)), closing(
            usb_packets(10110, proxy, video=True, destination=True)
        ) as events:
            for event in events:
                if isinstance(event, PhoneFrame):
                    self.session.snapshot(event)
                    break
                self.session.packet(event)
        self.assertEqual(stream.sendall.call_args_list, [call(b"D"), call(b"V")])
        self.pending[0].set_result(route())
        snap = self.session.snapshot(frame(10))
        image = event.decode()
        self.assertTrue(draw(image, Camera(), snap.ahead, snap.progress, None))
        self.assertTrue(image.any())

    def test_change_while_routing_and_clear(self):
        s = self.session
        for data in [point(), gps(), imu(0)]:
            s.packet(data)
        s.snapshot(frame(0))
        s.packet(point(-0.001))
        self.pending[0].set_result(route())
        self.assertIsNone(s.snapshot(frame(1)).ahead)
        self.pending[1].set_result(route(-1))
        self.assertLess(s.snapshot(frame(2)).ahead[1][-1], -15)
        s.packet(packet("destination", point=None))
        cleared = s.snapshot(frame(3))
        self.assertIsNone(cleared.ahead)
        self.assertEqual(cleared.status, WAITING)

    def test_stream_clocks_and_stale_data(self):
        s = self.session
        for data in [point(), gps(0, 0), imu(0), imu(100), gps(100, 7)]:
            s.packet(data)
        s.snapshot(frame(0))
        self.pending[0].set_result(route())
        self.assertEqual(s.snapshot(frame(50)).status, COURSE)
        self.assertEqual(s.nav.last_motion, 0)
        self.assertIsNotNone(s.snapshot(frame(100)).ahead)
        self.assertIsNone(s.snapshot(frame(401)).ahead)
        self.assertTrue(math.isfinite(s.nav.heading))

    def test_routing_failure_does_not_display_previous_route(self):
        s = self.session
        for data in [gps(), imu(0), point()]:
            s.packet(data)
        s.snapshot(frame(0))
        self.pending[0].set_exception(RuntimeError("no coverage"))
        self.assertIn("No route", s.snapshot(frame(10)).status)
        self.assertIsNone(s.snapshot(frame(20)).ahead)
        self.assertEqual(len(self.pending), 1)
        s.packet(point())
        s.snapshot(frame(30))
        self.assertEqual(len(self.pending), 2)

    def test_map_ending_short_reports_the_correct_endpoint(self):
        for endpoint, origin, target in [
            ("start", (0.01, 0), (0.0002, 0.001)),
            ("destination", (0, 0), (0.0002, 0.011)),
        ]:
            feature = {"type": "Feature", "properties": {}, "geometry": route().geojson}
            with self.subTest(endpoint=endpoint), patch(
                "live_navigation.plan", return_value=feature
            ):
                with self.assertRaises(RoadCoverageError) as failure:
                    local_route(None, origin, target)
                self.assertEqual(failure.exception.endpoint, endpoint)
                self.assertAlmostEqual(failure.exception.distance, 1113, delta=3)

    def test_retry_keeps_destination_and_waits_for_fresh_gps(self):
        s = self.session
        for data in [gps(), imu(0), point()]:
            s.packet(data)
        s.snapshot(frame(0))
        self.pending[0].set_exception(RoadCoverageError("destination", 5243.2))
        failed = s.snapshot(frame(10))
        self.assertIn("destination", failed.status)
        self.assertIn("5243 m", failed.match["route_error"])
        self.assertIsNone(failed.route)
        s.packet(gps(29000))
        s.snapshot(frame(29000))
        self.assertEqual(len(self.pending), 1)
        self.assertIn("Waiting for accurate GPS", s.snapshot(frame(32000)).status)
        self.assertEqual(len(self.pending), 1)
        s.packet(gps(33000))
        s.packet(imu(33000))
        s.snapshot(frame(33000))
        self.assertEqual(len(self.pending), 2)
        self.pending[1].set_result(route())
        ready = s.snapshot(frame(33010))
        self.assertIsNotNone(ready.ahead)
        self.assertIsNone(ready.match["route_error"])
        self.assertEqual(ready.revision, failed.revision)

    def test_clearing_destination_cancels_scheduled_retry(self):
        s = self.session
        for data in [gps(), imu(0), point()]:
            s.packet(data)
        s.snapshot(frame(0))
        self.pending[0].set_exception(RoadCoverageError("start"))
        self.assertIn("start", s.snapshot(frame(10)).status)
        s.packet(packet("destination", point=None))
        s.packet(gps(6000))
        cleared = s.snapshot(frame(6000))
        self.assertEqual(cleared.status, WAITING)
        self.assertIsNone(cleared.match["route_error"])
        self.assertEqual(len(self.pending), 1)

    def test_invalid_destination(self):
        for lon in (181, True, float("nan"), None):
            with self.assertRaises(ValueError):
                self.session.packet(point(lon))

    def test_phone_map_is_opt_in_and_sent_once_per_revision(self):
        s = self.session
        s.packet(point())
        s.nav.set_route(route())
        self.assertIsNone(s.map_reply())
        s.packet(
            packet("destination", point={"latitude": 0.0002, "longitude": 0.001}, map_request=9)
        )
        self.assertIsNone(s.map_reply())
        s.nav.set_route(route())
        message = s.map_reply()
        self.assertEqual(message[:1], b"L")
        self.assertEqual(int.from_bytes(message[1:5], "big"), len(message) - 5)
        self.assertEqual(
            json.loads(message[5:]),
            dict(request=9, rerouted=False, points=route().geojson["coordinates"]),
        )
        self.assertIsNone(s.map_reply())
        s.select(None)
        self.assertIsNone(s.map_reply())

    def test_usb_can_send_map_after_subscription_while_reading_gps(self):
        stream = Mock(recv=Mock(side_effect=[point(), gps()]))
        proxy = Mock(poll=Mock(return_value=None))
        response = Mock(side_effect=[None, b"L\x00\x00\x00\x02{}"])
        with patch.object(socket, "create_connection", return_value=nullcontext(stream)), closing(
            usb_packets(10110, proxy, destination=True, video=True, map_reply=response)
        ) as events:
            self.assertEqual(next(events), point().strip())
            self.assertEqual(next(events), gps().strip())
        self.assertEqual(
            stream.sendall.call_args_list, [call(b"D"), call(b"V"), call(b"L\x00\x00\x00\x02{}")]
        )


class RerouteTests(unittest.TestCase):
    def setUp(self):
        self.future = Future()
        self.submit = Mock(return_value=self.future)
        self.session = LiveSession(self.submit)
        self.target = (0.005, 0.0)
        self.session.select(self.target)
        self.original = self.road(0.0)
        self.session.nav.set_route(self.original)
        self.fix(0, offset=0.0)

    def road(self, offset):
        return PlannedRoute([[offset, 0], [offset, 0.004], [0, 0.005]])

    def fix(self, sec, offset=0.0002, speed=10, accuracy=3, course_acc=5, lat=None):
        ms = sec * 1000
        self.session.packet(
            packet(
                "gps",
                latitude=sec * 0.00009 if lat is None else lat,
                longitude=offset,
                timestamp_ms=ms,
                sequence=sec,
                speed_m_s=speed,
                horizontal_accuracy_m=accuracy,
                course_deg=0,
                course_accuracy_deg=course_acc,
            )
        )
        self.session.packet(imu(ms))
        return self.session.snapshot(frame(ms))

    def request(self):
        for sec in range(1, 4):
            snap = self.fix(sec)
            self.assertIsNone(snap.ahead)
        self.assertIn("Recalculating", snap.status)
        self.submit.assert_called_once_with((3 * 0.00009, 0.0002), self.target, heading=0)

    def test_switch_only_on_improvement_and_bump_recorded_revision(self):
        self.session.map_request = 7
        self.assertIsNotNone(self.session.map_reply())
        self.request()
        new = self.road(0.0002)
        self.future.set_result(new)
        snap = self.session.snapshot(frame(3020))
        self.assertIs(snap.route, new.geojson)
        self.assertTrue(snap.route["properties"]["rerouted"])
        self.assertIsNotNone(snap.ahead)
        self.assertEqual(snap.revision, 2)
        update = json.loads(self.session.map_reply()[5:])
        self.assertTrue(update["rerouted"])
        self.assertEqual(update["request"], 7)
        self.assertIs(self.session.target, self.target)
        self.assertIsNotNone(self.fix(4).ahead)

    def test_changing_lanes_on_the_same_highway_does_not_start_rerouting(self):
        self.session.nav.lane_lookup = Mock(return_value=4)
        for sec, offset in enumerate([4, 7, 10, 12, 12, 10], 1):
            # Integrate travel between GPS fixes, as in the real USB stream.
            for ms in range((sec - 1) * 1000 + 10, sec * 1000, 10):
                self.session.packet(imu(ms, rate=0))
            snap = self.fix(sec, offset=offset / 111320)
            self.assertIsNotNone(snap.ahead)
        self.assertIn("Multi-lane", snap.status)
        self.assertLessEqual(snap.ahead[0][-1], 25)
        self.assertIs(snap.route, self.original.geojson)
        self.submit.assert_not_called()

    def test_repeated_frames_spikes_stops_weak_fixes_and_arrival(self):
        self.fix(1)
        for ms in range(1010, 1200, 10):
            self.session.snapshot(frame(ms))
        self.assertIsNotNone(self.fix(2, offset=0).ahead)
        for k, kwargs in enumerate(
            [dict(speed=0), dict(accuracy=13), dict(course_acc=80), dict(lat=0.005, offset=0.0001)]
        ):
            for sec in range(3 + k * 4, 7 + k * 4):
                self.fix(sec, **kwargs)
        self.submit.assert_not_called()

    def test_rejoin_supersedes_pending_work(self):
        self.future.set_running_or_notify_cancel()
        self.request()
        self.assertIsNotNone(self.fix(4, offset=0).ahead)
        self.future.set_result(self.road(0.0002))
        self.assertIs(self.fix(5, offset=0).route, self.original.geojson)
        self.assertEqual(self.session.revision, 1)

    def test_clear_during_reroute(self):
        self.request()
        self.session.select(None)
        self.assertTrue(self.future.cancelled())
        self.assertIsNone(self.fix(4).route)
        self.assertIsNone(self.session.target)

    def test_failure_retries_without_replacing_with_a_poor_match(self):
        self.request()
        self.future.set_exception(RuntimeError("No graph"))
        for sec in range(4, 18):
            self.assertIs(self.fix(sec).route, self.original.geojson)
        self.assertEqual(self.submit.call_count, 1)
        retry = Future()
        retry.set_result(self.road(0))
        self.submit.return_value = retry
        self.assertIs(self.fix(18).route, self.original.geojson)
        self.assertEqual(self.submit.call_count, 2)
        self.assertEqual(self.session.revision, 1)


if __name__ == "__main__":
    unittest.main()
