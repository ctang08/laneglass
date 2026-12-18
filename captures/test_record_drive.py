"""Sensor and camera transport tests. No phone, camera, or location permissions required."""

import csv
import json
import socket
import time
import unittest
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

import record_drive as recorder
import route_check


class RecordingFolders(unittest.TestCase):
    def test_timestamp_and_same_second_collision(self):
        with TemporaryDirectory() as temp, patch.object(recorder, "datetime") as clock:
            clock.now.return_value.strftime.return_value = "drive_2026-01-02_12-00-00"
            first = recorder.create_drive(temp)
            second = recorder.create_drive(temp)
            self.assertEqual(first.name, "drive_2026-01-02_12-00-00")
            self.assertTrue(second.name.startswith(first.name + "_"))
            self.assertTrue(first.is_dir() and second.is_dir())


def packet(sequence):
    return (
        json.dumps(
            {
                "type": "gps",
                "version": 1,
                "sequence": sequence,
                "timestamp_ms": 1700000000000 + sequence,
                "latitude": 0,
                "longitude": 0,
                "horizontal_accuracy_m": 5,
                "speed_m_s": None,
                "course_deg": None,
            }
        ).encode()
        + b"\n"
    )


def motion(sequence, **changes):
    data = {
        "type": "imu",
        "version": 1,
        "session": "00000000-0000-4000-8000-000000000001",
        "sequence": sequence,
        "uptime_ns": sequence * 10_000_000,
        "phone_unix_ns": 1700000000000000000 + sequence * 10_000_000,
        "acceleration_m_s2": [-0.5, 0, 0],
        "rotation_rad_s": [0, 0.02, -0.03],
        "gravity_m_s2": [0, 0, -9.80665],
        "quaternion_xyzw": [0, 0, 0, 1],
    }
    return json.dumps({**data, **changes}).encode() + b"\n"


def jpeg_packet(sequence):
    frame = np.full((64, 96, 3), sequence * 20, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    uptime = sequence * 33_333_333
    unix = 1700000000000000000 + uptime
    return f"@jpeg {len(encoded)} {sequence} {uptime} {unix}\n".encode() + encoded.tobytes()


class PhoneVideoTests(unittest.TestCase):
    def test_binary_framing_across_every_boundary(self):
        jpeg = b"\xff\xd8\n@jpeg 9 2 3 4\n!camera ignored\n" + packet(3) + b"\xff\xd9"
        payload = f"@jpeg {len(jpeg)} 1 2 3\n".encode() + jpeg + motion(1)
        decoder = recorder.CameraStream()
        events = [event for byte in payload for event in decoder.feed(bytes([byte]))]
        self.assertEqual(events, [recorder.PhoneFrame(jpeg, 1, 2, 3), motion(1).strip()])

    def test_malformed_streams_are_bounded(self):
        for message in (b"@jpeg xyz\n", b"@jpeg 5000000 1 2 3\n", b"@jpeg 0 1 2 3\n", b"x" * 65536):
            with self.subTest(message=message[:30]), self.assertRaises(RuntimeError):
                list(recorder.CameraStream().feed(message))

    def test_usb_camera_and_route_recording_until_interrupt(self):
        route = b'{"type":"route_sample","version":1,"points":[],"total":0}\n'
        one = jpeg_packet(1)
        chunks = [
            route + packet(1) + motion(1) + one[:5],
            TimeoutError(),
            one[5:100],
            one[100:] + motion(2) + jpeg_packet(2) + packet(2) + jpeg_packet(4),
            KeyboardInterrupt(),
        ]
        stream = Mock(recv=Mock(side_effect=chunks))
        proxy = Mock()
        proxy.poll.return_value = None
        with TemporaryDirectory() as temp, patch.object(
            recorder, "usb_forwarder", return_value=nullcontext(proxy)
        ), patch.object(
            socket, "create_connection", return_value=nullcontext(stream)
        ), patch.object(
            recorder, "check_during_drive"
        ) as check, patch.object(
            cv2, "VideoCapture"
        ) as mac:
            folder = recorder.record_drive(output=Path(temp), usb=True, sample_route=True)
            mac.assert_not_called()
            check.assert_called_once_with(json.loads(route))
            self.assertEqual([call.args[0] for call in stream.sendall.call_args_list], [b"R", b"V"])
            self.assertEqual(
                {p.name for p in folder.iterdir()},
                {"video.mp4", "timestamps.csv", "gps.csv", "imu.csv"},
            )

            def read_csv(name):
                with (folder / name).open() as f:
                    return list(csv.DictReader(f))

            gps = read_csv("gps.csv")
            imu = read_csv("imu.csv")
            frames = read_csv("timestamps.csv")
            self.assertEqual([r["sequence"] for r in gps], ["1", "2"])
            self.assertEqual([r["sequence"] for r in imu], ["1", "2"])
            self.assertEqual([r["sequence"] for r in frames], ["1", "2", "4"])
            self.assertEqual(frames[0]["uptime_ns"], "33333333")
            self.assertEqual(frames[-1]["phone_unix_ns"], "1700000000133333332")
            self.assertEqual(
                len({int(r["unix_ns"]) - int(r["elapsed_ns"]) for r in gps + imu + frames}), 1
            )
            self.assertGreater((folder / "video.mp4").stat().st_size, 0)

    def test_denied_permission_does_not_create_drive(self):
        stream = Mock(recv=Mock(return_value=packet(1) + b"!camera Allow Camera access\n"))
        proxy = Mock()
        proxy.poll.return_value = None
        with TemporaryDirectory() as temp, patch.object(
            recorder, "usb_forwarder", return_value=nullcontext(proxy)
        ), patch.object(socket, "create_connection", return_value=nullcontext(stream)):
            with self.assertRaisesRegex(RuntimeError, "Allow Camera access"):
                recorder.record_drive(output=Path(temp), usb=True)
            stream.sendall.assert_called_once_with(b"V")
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_disconnect_finalizes_clip_without_reconnecting(self):
        stream = Mock(
            recv=Mock(side_effect=[packet(1) + jpeg_packet(1) + jpeg_packet(2)[:100], b""])
        )
        proxy = Mock()
        proxy.poll.return_value = None
        with TemporaryDirectory() as temp, patch.object(
            recorder, "usb_forwarder", return_value=nullcontext(proxy)
        ), patch.object(socket, "create_connection", return_value=nullcontext(stream)) as connect:
            with self.assertRaisesRegex(RuntimeError, "camera disconnected"):
                recorder.record_drive(output=Path(temp), usb=True)
            connect.assert_called_once()
            (folder,) = Path(temp).glob("drive_*")
            clip = cv2.VideoCapture(str(folder / "video.mp4"))
            try:
                ok, frame = clip.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2], (64, 96))
                self.assertFalse(clip.read()[0])
            finally:
                clip.release()

    def test_start_needs_gps_and_video(self):
        for data, message in [(packet(1), "No iPhone video"), (jpeg_packet(1), "No GPS fix")]:
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                recorder.wait_for_camera(recorder.CameraStream().feed(data))


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.route = {
            "type": "route_sample",
            "version": 1,
            "total": 3,
            "points": [
                {"index": i, "latitude": 12.34567, "longitude": -74 + i / 100} for i in range(3)
            ],
        }

    def test_sqlite_validates_shape_bounds_and_order(self):
        self.assertEqual(route_check.check_geometry(self.route), (3, 3, 3))
        self.assertIsNone(route_check.check_geometry({"total": 0, "points": []}))
        for field, value in [("index", 2), ("latitude", 91), ("longitude", float("nan"))]:
            with self.subTest(field=field):
                bad = [p.copy() for p in self.route["points"]]
                bad[1][field] = value
                with self.assertRaises(ValueError):
                    route_check.check_geometry(dict(self.route, points=bad))

    def test_opt_in_tcp_sample_never_becomes_sensor_data(self):
        data = json.dumps(self.route).encode()
        proxy = Mock()
        proxy.poll.return_value = None
        stream = Mock()
        stream.recv.side_effect = [data[:20], data[20:] + b"\n" + packet(1) + motion(1)]
        received = []
        with patch.object(socket, "create_connection", return_value=nullcontext(stream)), closing(
            recorder.usb_packets(10110, proxy, received.append)
        ) as source:
            self.assertEqual(next(source), b"")
            mixed = next(source)
        stream.sendall.assert_called_once_with(b"R")
        self.assertEqual(received, [self.route])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with recorder.gps_recorder(
                folder, time.monotonic_ns(), time.time_ns(), iter([]), mixed
            ):
                pass
            self.assertEqual({p.name for p in folder.iterdir()}, {"gps.csv", "imu.csv"})
            for path in folder.iterdir():
                self.assertNotIn("12.34567", path.read_text())

    def test_plain_usb_does_not_request_a_route(self):
        proxy = Mock()
        proxy.poll.return_value = None
        stream = Mock()
        stream.recv.return_value = packet(1)
        with patch.object(socket, "create_connection", return_value=nullcontext(stream)), closing(
            recorder.usb_packets(10110, proxy)
        ) as source:
            self.assertTrue(next(source))
        stream.sendall.assert_not_called()

    def test_inspection_closes_memory_database(self):
        with patch.object(route_check, "preview_points") as preview:
            route_check.check_geometry(self.route, preview=True)
        db = preview.call_args.args[0]
        with self.assertRaises(route_check.sqlite3.ProgrammingError):
            db.execute("SELECT * FROM route_points")


class GPSTests(unittest.TestCase):
    def test_motion_validation_and_gps_startup(self):
        invalid = (
            motion(1, session="invalid")
            + motion(2, uptime_ns=True)
            + motion(3, rotation_rad_s=[0, 1])
            + motion(4, quaternion_xyzw=None)
            + motion(5, gravity_m_s2=[1, 0, float("nan")])
        )
        self.assertEqual(list(recorder.sensor_rows(invalid)), [])
        self.assertEqual(list(recorder.fixes(motion(6))), [])
        mixed = motion(7) + packet(1) + motion(8)
        first = recorder.wait_for_fix(iter([invalid, motion(6), mixed]), usb=True)
        self.assertEqual(first, mixed)
        self.assertEqual([kind for kind, _ in recorder.sensor_rows(first)], ["imu", "gps", "imu"])

    def test_motion_check_measures_rate_and_gaps(self):
        samples = iter([packet(1)] + [motion(i) for i in range(201) if i != 50])
        with patch.object(recorder, "gps_packets", return_value=nullcontext(samples)), patch(
            "builtins.print"
        ) as out, patch.object(cv2, "VideoCapture") as camera:
            recorder.check_motion(10110, usb=True)
        camera.assert_not_called()
        self.assertIn("99.5 Hz", out.call_args_list[0].args[0])
        self.assertIn("1 missing", out.call_args_list[0].args[0])

    def test_motion_csv_separate_from_gps(self):
        start = time.monotonic_ns()
        epoch = time.time_ns()
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = iter([motion(2) + packet(2) + motion(3)])
            with recorder.gps_recorder(folder, start, epoch, source, packet(1) + motion(1)):
                pass
            with (folder / "gps.csv").open() as stream:
                gps = list(csv.DictReader(stream))
            with (folder / "imu.csv").open() as stream:
                imu = list(csv.DictReader(stream))
            self.assertEqual([r["sequence"] for r in gps], ["1", "2"])
            self.assertEqual([r["sequence"] for r in imu], ["1", "2", "3"])
            self.assertEqual(imu[1]["uptime_ns"], "20000000")
            self.assertEqual(imu[1]["phone_unix_ns"], "1700000000020000000")
            self.assertEqual(imu[1]["accel_x_m_s2"], "-0.5")
            self.assertEqual(imu[1]["gyro_z_rad_s"], "-0.03")
            self.assertEqual(imu[1]["gravity_z_m_s2"], "-9.80665")
            self.assertEqual(imu[1]["quat_w"], "1")
            self.assertEqual(imu[1]["elapsed_ns"], gps[1]["elapsed_ns"])
            self.assertTrue(all(int(r["unix_ns"]) - int(r["elapsed_ns"]) == epoch for r in imu))

    def test_usb_split_batched_and_interrupted_lines(self):
        first = packet(1)
        batch = first[12:] + b"bad data\n" + packet(2) + b'{"incomplete":'
        streams = [
            Mock(recv=Mock(side_effect=[first[:12], TimeoutError(), batch, b""])),
            Mock(recv=Mock(return_value=packet(3))),
        ]
        proxy = Mock()
        proxy.poll.return_value = None
        connections = [nullcontext(stream) for stream in streams]
        with patch.object(socket, "create_connection", side_effect=connections), patch.object(
            time, "sleep"
        ), closing(recorder.usb_packets(10110, proxy)) as source:
            self.assertEqual(next(source), b"")
            self.assertEqual(next(source), b"")
            self.assertEqual([fix[7] for fix in recorder.fixes(next(source))], [1, 2])
            self.assertEqual(next(source), b"")
            self.assertEqual([fix[7] for fix in recorder.fixes(next(source))], [3])

    def test_usb_cleanup_on_interrupt(self):
        with patch.object(recorder.shutil, "which", return_value="/bin/iproxy"), patch.object(
            recorder.subprocess, "Popen"
        ) as launch:
            child = launch.return_value
            child.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt), recorder.usb_forwarder(0):
                raise KeyboardInterrupt
            self.assertIn("-l", launch.call_args.args[0])
            self.assertIn("127.0.0.1", launch.call_args.args[0])
            child.terminate.assert_called_once()
            child.wait.assert_called_once()

    def test_usb_check_timeout(self):
        with patch.object(time, "monotonic", side_effect=[0, 31]):
            with self.assertRaisesRegex(RuntimeError, "No USB fix"):
                recorder.wait_for_fix(iter([b"bad data"]), usb=True)

    def test_default_runs_past_ten_minutes_until_interrupt(self):
        camera = Mock()
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        camera.read.side_effect = [(True, frame), (True, frame), KeyboardInterrupt]
        with TemporaryDirectory() as temp, patch.object(
            cv2, "VideoCapture", return_value=camera
        ), patch.object(
            recorder.sys, "argv", ["record_drive.py", "--camera-only", "--output", temp]
        ), patch.object(
            time, "monotonic_ns", side_effect=[0, 1, 601_000_000_000]
        ):
            recorder.main()
            camera.release.assert_called_once()
            (folder,) = Path(temp).glob("drive_*")
            with (folder / "timestamps.csv").open() as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual([int(row["elapsed_ns"]) for row in frames], [1, 601_000_000_000])
            self.assertEqual(camera.read.call_count, 3)
            self.assertGreater((folder / "video.mp4").stat().st_size, 0)

    def test_wifi_json_and_nmea(self):
        rmc = b"$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx, socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM
        ) as tx:
            rx.bind(("127.0.0.1", 0))
            rx.settimeout(1)
            source = recorder.udp_packets(rx)
            tx.sendto(packet(1).strip(), rx.getsockname())
            tx.sendto(rmc, rx.getsockname())
            tx.sendto(motion(1).strip(), rx.getsockname())
            self.assertEqual(next(recorder.fixes(next(source)))[7], 1)
            self.assertEqual(next(recorder.fixes(next(source)))[4], "230394")
            self.assertEqual(next(recorder.sensor_rows(next(source)))[0], "imu")

    def test_recording_keeps_first_usb_fix_and_frame_clock(self):
        camera = Mock()
        frame = np.zeros((64, 96, 3), dtype=np.uint8)

        def read_frame():
            time.sleep(0.01)
            return True, frame

        camera.read.side_effect = read_frame
        source = iter([b"", packet(1), packet(2) + packet(3)])
        with TemporaryDirectory() as temp, patch.object(
            cv2, "VideoCapture", return_value=camera
        ), patch.object(recorder, "gps_packets", return_value=nullcontext(source)):
            folder = recorder.record_drive(
                output=Path(temp), duration=0.15, usb=True, mac_camera=True
            )
            with (folder / "gps.csv").open() as stream:
                gps = list(csv.DictReader(stream))
            with (folder / "timestamps.csv").open() as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual([row["sequence"] for row in gps], ["1", "2", "3"])
            self.assertEqual(gps[0]["speed_m_s"], "")
            self.assertEqual(gps[0]["timestamp_ms"], "1700000000001")
            self.assertTrue(frames)
            self.assertGreater((folder / "video.mp4").stat().st_size, 0)
            self.assertEqual(
                len({int(r["unix_ns"]) - int(r["elapsed_ns"]) for r in gps + frames}), 1
            )
            camera.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
