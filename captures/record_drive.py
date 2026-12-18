"""Record video, GPS and iPhone motion until Ctrl+C or an optional time limit.

Frame and GPS elapsed_ns use the same monotonic clock at host receipt.
unix_ns is anchored to the host wall clock at startup. Use timestamps.csv
for alignment, since video.mp4 plays back at a constant nominal frame rate.
For Carthing GPS packets, timestamp_ms is the iPhone's original fix time.
imu.csv uses the same Mac receipt clock plus phone uptime and estimated Unix
sample time. Motion axes follow the phone, with gravity separate from acceleration.
Use --usb for iPhone rear video, GPS and motion via iproxy. Phone frames
also have the original camera sample time converted to phone uptime.
"""

import argparse
import csv
import json
import math
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple
from uuid import UUID, uuid4

import cv2
import numpy as np

from collect_frames import RESERVE_BYTES
from route_check import check_during_drive, report_sample, route_replies

DRIVES = Path(__file__).resolve().parent / "drives" / "unseen_data"


def create_drive(output):
    """Use the local start time and reserve a fresh directory for every recording."""
    base = datetime.now().strftime("drive_%Y-%m-%d_%H-%M-%S")
    folder = Path(output) / base
    try:
        if folder.parent.resolve() == DRIVES and (DRIVES.parent / "trained" / base).exists():
            raise FileExistsError(base)
        folder.mkdir(parents=True)
    except FileExistsError:
        folder = Path(output) / f"{base}_{uuid4().hex[:8]}"
        folder.mkdir(parents=True)
    return folder


def coordinate(raw, direction, hemispheres, limit):
    degrees, minutes = divmod(float(raw), 100)
    value = degrees + minutes / 60
    if direction not in tuple(hemispheres) or minutes >= 60 or not 0 <= value <= limit:
        raise ValueError("Invalid GPS coordinate")
    return value if direction == hemispheres[0] else -value


def parse_rmc(line):
    """Return a valid NMEA RMC fix, ignoring other messages and bad fixes."""
    if not line.startswith("$"):
        return None
    body, marker, checksum = line.strip()[1:].partition("*")
    if marker:
        actual = 0
        for char in body:
            actual ^= ord(char)
        if checksum.upper() != f"{actual:02X}":
            return None
    fields = body.split(",")
    if len(fields) < 10 or not fields[0].endswith("RMC") or fields[2] != "A":
        return None
    try:
        lat = coordinate(fields[3], fields[4], "NS", 90)
        lon = coordinate(fields[5], fields[6], "EW", 180)
        speed = float(fields[7]) * 0.514444 if fields[7] else None
        course = float(fields[8]) if fields[8] else None
        if speed is not None and (not math.isfinite(speed) or speed < 0):
            return None
        if course is not None and not 0 <= course <= 360:
            return None
        return lat, lon, speed, course, fields[9], fields[1]
    except ValueError:
        return None


IMU_COLUMNS = [
    "session",
    "sequence",
    "uptime_ns",
    "phone_unix_ns",
    "accel_x_m_s2",
    "accel_y_m_s2",
    "accel_z_m_s2",
    "gyro_x_rad_s",
    "gyro_y_rad_s",
    "gyro_z_rad_s",
    "gravity_x_m_s2",
    "gravity_y_m_s2",
    "gravity_z_m_s2",
    "quat_x",
    "quat_y",
    "quat_z",
    "quat_w",
]


def parse_motion(data):
    """Validate one Core Motion sample before writing it to imu.csv."""
    session = str(UUID(data["session"]))
    times = [data[key] for key in ("sequence", "uptime_ns", "phone_unix_ns")]
    if any(type(n) is not int or not 0 <= n < 2**63 for n in times):
        raise ValueError("Invalid IMU counter or timestamp")
    values = []
    for key, size in (
        ("acceleration_m_s2", 3),
        ("rotation_rad_s", 3),
        ("gravity_m_s2", 3),
        ("quaternion_xyzw", 4),
    ):
        vector = data[key]
        if (
            not isinstance(vector, list)
            or len(vector) != size
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in vector)
        ):
            raise ValueError(key)
        values.extend(vector)
    return session, *times, *values


def sensor_rows(packet):
    """Decode each complete line once, even if TCP coalesces GPS and IMU."""
    for line in packet.decode("ascii", errors="replace").splitlines():
        if line.startswith("$"):
            fix = parse_rmc(line)
            if fix:
                yield "gps", (*fix, None, None, None, None, None)
            continue
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
            if type(data.get("version")) is not int or data["version"] != 1:
                continue
            if data.get("type") == "imu" and isinstance(data.get("session"), str):
                yield "imu", parse_motion(data)
            elif data.get("type") == "gps":
                fix = gps_fields(data)
                if fix:
                    yield "gps", fix
        except (ValueError, KeyError, OverflowError, RecursionError):
            continue


def gps_fields(data):
    try:

        def number(key, low=0, high=math.inf, optional=False):
            value = data.get(key)
            if optional and value is None:
                return None
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(key)
            return value

        stamp = data["timestamp_ms"]
        seq = data["sequence"]
        if type(stamp) is not int or type(seq) is not int or stamp < 0 or seq < 0:
            return None
        utc = datetime.fromtimestamp(stamp // 1000, timezone.utc)
        return (
            number("latitude", -90, 90),
            number("longitude", -180, 180),
            number("speed_m_s", optional=True),
            number("course_deg", high=360, optional=True),
            utc.strftime("%d%m%y"),
            f"{utc:%H%M%S}.{stamp % 1000:03d}",
            stamp,
            seq,
            number("horizontal_accuracy_m"),
            number("speed_accuracy_m_s", optional=True),
            number("course_accuracy_deg", optional=True),
        )
    except (ValueError, KeyError, OverflowError, OSError, RecursionError):
        return None


def show_destination(port):
    if not 1 <= port <= 65535:
        raise ValueError("GPS port must be between 1 and 65535.")
    if sys.platform == "darwin":
        try:
            interfaces = subprocess.check_output(["/sbin/ifconfig"], text=True)
            for line in interfaces.splitlines():
                parts = line.split()
                if parts[:1] == ["inet"] and not parts[1].startswith("127."):
                    print(f"Possible phone destination: {parts[1]} UDP port {port}")
        except OSError:
            pass
    print(f"Listening for GPS, motion or NMEA RMC on UDP {port}.", flush=True)


@contextmanager
def usb_forwarder(port):
    """Run a private, USB-only iproxy for exactly this check or recording."""
    executable = shutil.which("iproxy")
    if not executable:
        raise RuntimeError("USB requires iproxy. Install it with 'brew install libusbmuxd'.")
    # Avoid connecting to an unrelated listener if iproxy cannot bind.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(
                f"Local TCP port {port} is busy. Stop the other recorder or iproxy."
            ) from error
    print("Waiting for USB. Select USB and tap Start streaming on the iPhone.", flush=True)
    proxy = subprocess.Popen(
        [executable, "-l", "-s", "127.0.0.1", f"{port}:10110"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        yield proxy
    finally:
        if proxy.poll() is None:
            proxy.terminate()
            try:
                proxy.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proxy.kill()
                proxy.wait()


class PhoneFrame(NamedTuple):
    jpeg: bytes
    sequence: int
    uptime_ns: int
    phone_unix_ns: int

    def decode(self):
        frame = cv2.imdecode(np.frombuffer(self.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Unreadable JPEG from iPhone.")
        return frame


class CameraStream:
    """Read JSON lines interleaved with @jpeg headers and exact-length binary payloads."""

    def __init__(self):
        self.buffer = bytearray()
        self.length = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        while self.buffer:
            if self.length:
                if len(self.buffer) < self.length:
                    return
                jpeg = bytes(self.buffer[: self.length])
                del self.buffer[: self.length]
                self.length = 0
                yield PhoneFrame(jpeg, *self.stamps)
                continue
            end = self.buffer.find(b"\n")
            if end > 65535 or (end == -1 and len(self.buffer) > 65535):
                raise RuntimeError("Oversized USB message header.")
            if end == -1:
                return
            line = bytes(self.buffer[:end])
            del self.buffer[: end + 1]
            if line.startswith(b"!camera "):
                raise RuntimeError(line[8:].decode("utf-8", errors="replace"))
            if line.startswith(b"@jpeg "):
                fields = line.split()[1:]
                if len(fields) != 4 or any(not v.isdigit() or len(v) > 19 for v in fields):
                    raise RuntimeError("Malformed iPhone frame header.")
                self.length, *self.stamps = map(int, fields)
                if not 0 < self.length <= 4 * 1024 * 1024:
                    raise RuntimeError("Invalid iPhone frame length.")
            else:
                yield line


def usb_packets(port, proxy, on_route=None, video=False, *, destination=False, map_reply=None):
    """Reconnect for sensors. Never splice two camera sessions into a single clip."""
    while True:
        if proxy.poll() is not None:
            raise RuntimeError(f"iproxy exited with status {proxy.returncode}. Check port {port}.")
        received = False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2) as sock:
                if destination:
                    sock.sendall(b"D")
                if on_route is not None:
                    sock.sendall(b"R")
                if video:
                    decoder = CameraStream()
                    sock.sendall(b"V")
                pending = b""
                while True:
                    if map_reply is not None and (message := map_reply()):
                        sock.sendall(message)
                    try:
                        chunk = sock.recv(65535)
                    except TimeoutError:
                        yield b""
                        continue
                    if not chunk:
                        break
                    if video:
                        if not received:
                            print(
                                "USB connected. Allow camera access in Carthing GPS if prompted.",
                                flush=True,
                            )
                            received = True
                        for event in decoder.feed(chunk):
                            if on_route is not None and isinstance(event, bytes):
                                for reply in route_replies(event):
                                    on_route(reply)
                            yield event
                        continue
                    pending += chunk
                    # TCP can split one fix or combine many fixes in a single read.
                    lines, _, pending = pending.rpartition(b"\n")
                    if len(pending) > 65535:
                        break
                    if lines and not received:
                        print("USB stream connected.", flush=True)
                        received = True
                    if on_route is not None:
                        for reply in route_replies(lines):
                            on_route(reply)
                    yield lines
        except OSError:
            pass  # iproxy starting, app not listening, or cable disconnected.
        if received and video:
            raise RuntimeError("USB camera disconnected. Reconnect and start a new drive.")
        if received:
            print("Warning: USB stream disconnected. Reconnecting…", flush=True)
        time.sleep(0.25)
        yield b""


def udp_packets(sock):
    while True:
        try:
            yield sock.recv(65535)
        except TimeoutError:
            yield b""


@contextmanager
def gps_packets(port, usb, on_route=None, video=False):
    if port is None:
        yield None
    elif usb:
        with usb_forwarder(port) as proxy, closing(
            usb_packets(port, proxy, on_route, video)
        ) as packets:
            yield packets
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            show_destination(port)
            sock.bind(("", port))
            sock.settimeout(0.2)
            yield udp_packets(sock)


def fixes(packet):
    for kind, row in sensor_rows(packet):
        if kind == "gps":
            yield row


def parse_gps(line):
    """Accept a single Carthing GPS or NMEA RMC line."""
    return next(fixes(line.encode("ascii", errors="replace")), None)


def wait_for_fix(packets, usb):
    deadline = time.monotonic() + 30
    for packet in packets:
        if any(fixes(packet)):
            return packet
        if time.monotonic() >= deadline:
            break
    if usb:
        raise RuntimeError(
            "No USB fix in 30s. Check the data cable, trust this Mac, and keep "
            "Carthing GPS open in USB mode with streaming started."
        )
    raise RuntimeError("No valid GPS fix in 30s. Check IP, port, location and network permissions.")


def check_gps(port, usb=False):
    """Test reception without opening the camera or saving location data."""
    with gps_packets(port, usb) as packets:
        wait_for_fix(packets, usb)
        print("Received a valid GPS fix. Ready to record.")


def check_route(port, *, preview=False):
    """Release USB before inspecting the sample so the phone can stop streaming."""
    if preview and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("Use Terminal for --inspect-route or --check-route for a summary.")
    replies = []
    with gps_packets(port, usb=True, on_route=replies.append) as packets:
        deadline = time.monotonic() + 30
        for _ in packets:
            if replies or time.monotonic() >= deadline:
                break
    if not replies:
        raise RuntimeError(
            "No route reply in 30s. Check the USB cable and start streaming in the updated app."
        )
    report_sample(replies[-1], preview=preview)


def check_motion(port, usb=False):
    """Measure delivered motion samples over two seconds of phone sensor time."""
    with gps_packets(port, usb) as packets:
        deadline = time.monotonic() + 30
        session = None
        gps_seen = False
        for packet in packets:
            for kind, row in sensor_rows(packet):
                if kind == "gps":
                    gps_seen = True
                    continue
                current, seq, stamp = row[:3]
                if current != session:
                    session, first, previous, count, gaps = current, stamp, seq, 1, 0
                    continue
                if seq <= previous:
                    continue
                gaps += seq - previous - 1
                previous = seq
                count += 1
                span = (stamp - first) / 1e9
                if span >= 2:
                    print(
                        f"Received {count} motion samples in {span:.2f}s "
                        f"({(count - 1) / span:.1f} Hz, {gaps} missing sequence numbers)."
                    )
                    print("GPS fix also received." if gps_seen else "No GPS fix during this check.")
                    return
            if time.monotonic() >= deadline:
                break
    raise RuntimeError(
        "No sustained motion stream in 30s. Check the iPhone app's Core Motion status."
    )


@contextmanager
def sensor_writer(folder, epoch):
    with ExitStack() as files:
        stream = files.enter_context((folder / "gps.csv").open("w", newline="", buffering=1))
        rows = csv.writer(stream)
        rows.writerow(
            [
                "elapsed_ns",
                "unix_ns",
                "latitude",
                "longitude",
                "speed_m_s",
                "course_deg",
                "utc_ddmmyy",
                "utc_hhmmss",
                "timestamp_ms",
                "sequence",
                "horizontal_accuracy_m",
                "speed_accuracy_m_s",
                "course_accuracy_deg",
            ]
        )
        count = 0
        warned = False
        motion_rows = None
        motion_count = 0

        def write(packet, elapsed):
            nonlocal count, motion_rows, motion_count, warned
            for kind, fix in sensor_rows(packet):
                if kind == "imu":
                    if motion_rows is None:
                        motion_file = files.enter_context(
                            (folder / "imu.csv").open("w", newline="", buffering=1)
                        )
                        motion_rows = csv.writer(motion_file)
                        motion_rows.writerow(["elapsed_ns", "unix_ns", *IMU_COLUMNS])
                        print("Recording Core Motion to imu.csv.", flush=True)
                    motion_rows.writerow([elapsed, epoch + elapsed, *fix])
                    motion_count += 1
                    continue
                rows.writerow([elapsed, epoch + elapsed, *fix])
                count += 1
                if count == 1:
                    print("Received first GPS fix.", flush=True)
            if not count and not warned and elapsed > 5_000_000_000:
                print("Warning: still waiting for a valid GPS fix.", flush=True)
                warned = True

        try:
            yield write
        finally:
            print(f"Recorded {count} GPS fixes." if count else "Warning: no GPS fixes recorded.")
            if motion_count:
                print(f"Recorded {motion_count} motion samples.")
            else:
                print("Warning: no motion samples recorded.")


@contextmanager
def gps_recorder(folder, start, epoch, packets, first_packet=b""):
    if packets is None:
        yield
        return
    stop = threading.Event()
    with sensor_writer(folder, epoch) as write, ThreadPoolExecutor(max_workers=1) as pool:

        def receive():
            for packet in packets:
                write(packet, time.monotonic_ns() - start)
                if stop.is_set():
                    break

        write(first_packet, 0)
        task = pool.submit(receive)
        try:
            yield
        finally:
            stop.set()
            task.result()


def local_frames(camera, start, duration):
    while duration is None or time.monotonic_ns() - start < duration * 1e9:
        ok, frame = camera.read()
        now = time.monotonic_ns()
        if not ok:
            raise RuntimeError("Camera feed stopped.")
        yield frame, now, ()


def wait_for_camera(packets):
    """Require both sources before creating a drive. Keep a short sensor preroll."""
    deadline = time.monotonic() + 30
    latest_fix = None
    video_seen = False
    sensors = deque(maxlen=256)
    for event in packets:
        now = time.monotonic_ns()
        if isinstance(event, PhoneFrame):
            video_seen = True
            if latest_fix is not None:
                frame = event.decode()
                return [latest_fix, *sensors], (frame, now, event[1:])
        elif event:
            if any(fixes(event)):
                latest_fix = (now, event)
                sensors.clear()
            elif latest_fix is not None:
                sensors.append((now, event))
        if time.monotonic() >= deadline:
            break
    if not video_seen:
        raise RuntimeError(
            "No iPhone video in 30s. Start USB streaming in Carthing GPS and allow Camera access."
        )
    raise RuntimeError("No GPS fix in 30s. Check location permission and satellite reception.")


def phone_frames(packets, first, write, start, duration):
    last = first[1]
    yield first
    for event in packets:
        now = time.monotonic_ns()
        if duration is not None and now - first[1] >= duration * 1e9:
            return
        if now - last > 5_000_000_000:
            raise RuntimeError("iPhone camera stalled for 5 seconds. Check Carthing GPS and USB.")
        if isinstance(event, PhoneFrame):
            last = now
            yield event.decode(), now, event[1:]
        elif event:
            write(event, now - start)


@contextmanager
def video_writer(folder, start, epoch, fps, phone=False):
    """Write one timestamp per camera frame and an optional synchronized overlay."""
    writers = []
    count = 0
    next_check = start
    first_stamps = last_stamps = size = None
    with (folder / "timestamps.csv").open("w", newline="") as stream:
        rows = csv.writer(stream)
        extra = ["sequence", "uptime_ns", "phone_unix_ns"] if phone else []
        rows.writerow(["frame", "elapsed_ns", "unix_ns", *extra])

        def write(frame, now, stamps, preview=None):
            nonlocal count, next_check, first_stamps, last_stamps, size
            if now >= next_check:
                stream.flush()
                if shutil.disk_usage(folder).free < RESERVE_BYTES:
                    raise RuntimeError("Stopped to keep 512 MiB of disk space free.")
                next_check = now + 1_000_000_000
            images = [frame] if preview is None else [frame, preview]
            if not writers:
                size = frame.shape[1::-1]
                for name in ("video.mp4", "preview.mp4")[: len(images)]:
                    writer = cv2.VideoWriter(
                        str(folder / name), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
                    )
                    writers.append(writer)
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open encoder for {name}.")
                print(f"Recording {size[0]}x{size[1]} at nominal {fps:g} FPS.", flush=True)
            if len(images) != len(writers) or any(image.shape[1::-1] != size for image in images):
                raise RuntimeError("Camera resolution changed during recording.")
            for writer, image in zip(writers, images):
                writer.write(image)
            rows.writerow([count, now - start, epoch + (now - start), *stamps])
            if phone:
                first_stamps = first_stamps or stamps
                last_stamps = stamps
            count += 1

        try:
            yield write
        finally:
            for writer in writers:
                writer.release()
            print(f"Recorded {count} frames.", flush=True)
            if phone and count > 1:
                span = (last_stamps[1] - first_stamps[1]) / 1e9
                missing = last_stamps[0] - first_stamps[0] + 1 - count
                if span > 0:
                    print(
                        f"iPhone video averaged {(count - 1) / span:.1f} fps, {missing} missing sequence numbers."
                    )


def record_video(frames, folder, start, epoch, fps, phone=False):
    with video_writer(folder, start, epoch, fps, phone) as write:
        for frame, now, stamps in frames:
            write(frame, now, stamps)


def record_drive(
    camera_index=0,
    output=DRIVES,
    duration=None,
    fps=30,
    route=None,
    calibration=None,
    gps_port=10110,
    usb=False,
    sample_route=False,
    mac_camera=False,
):
    """Record one drive and return its directory. Ctrl+C finalizes the clip."""
    if camera_index < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Use a nonnegative camera index and positive FPS.")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("Duration must be a positive number of seconds.")
    metadata = {}
    for name, source in (("route.json", route), ("calibration.json", calibration)):
        if source is not None:
            data = Path(source).read_bytes()
            json.loads(data)
            metadata[name] = data

    phone = usb and not mac_camera
    if phone and (camera_index != 0 or fps != 30):
        raise ValueError(
            "iPhone capture uses the rear camera at 30 fps. Use --mac-camera for --camera or custom --fps."
        )
    with ExitStack() as stack:
        if not phone:
            backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
            camera = cv2.VideoCapture(camera_index, backend)
            stack.callback(camera.release)
            if not camera.isOpened():
                raise RuntimeError("Cannot open camera. Check permissions and --camera index.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_FPS, fps)
        on_route = check_during_drive if sample_route else None
        packets = stack.enter_context(gps_packets(gps_port, usb, on_route, video=phone))
        if phone:
            sensors, first_frame = wait_for_camera(packets)
            start = sensors[0][0]
            epoch = time.time_ns() - (time.monotonic_ns() - start)
        else:
            first = wait_for_fix(packets, usb) if usb else b""
            start, epoch = time.monotonic_ns(), time.time_ns()
        folder = create_drive(output)
        for name, data in metadata.items():
            (folder / name).write_bytes(data)
        print(f"Saving to {folder.resolve()}. Press Ctrl+C to stop.", flush=True)
        if phone:
            write = stack.enter_context(sensor_writer(folder, epoch))
            for now, packet in sensors:
                write(packet, now - start)
            frames = phone_frames(packets, first_frame, write, start, duration)
        else:
            stack.enter_context(gps_recorder(folder, start, epoch, packets, first))
            frames = local_frames(camera, start, duration)
        try:
            record_video(frames, folder, start, epoch, fps, phone)
        except KeyboardInterrupt:
            pass
        return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mac-camera",
        action="store_true",
        help="use a Mac camera with USB phone sensors instead of the iPhone rear camera",
    )
    parser.add_argument("--camera", dest="camera_index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DRIVES)
    parser.add_argument(
        "--duration", type=float, help="stop after this many seconds (default: run until Ctrl+C)"
    )
    parser.add_argument("--fps", type=float, default=30, help="requested and playback FPS")
    parser.add_argument("--route", type=Path, help="planned route JSON to copy at startup")
    parser.add_argument("--calibration", type=Path, help="camera calibration JSON to copy")
    gps = parser.add_mutually_exclusive_group()
    gps.add_argument(
        "--usb",
        action="store_true",
        help="record iPhone rear video, GPS and motion over USB via iproxy",
    )
    gps.add_argument(
        "--gps-port",
        type=int,
        default=10110,
        help="UDP port for Carthing GPS JSON or NMEA RMC (default 10110)",
    )
    gps.add_argument(
        "--camera-only",
        dest="gps_port",
        action="store_const",
        const=None,
        help="disable the GPS listener",
    )
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument(
        "--check-gps", action="store_true", help="test GPS only for up to 30 seconds"
    )
    checks.add_argument(
        "--check-motion",
        action="store_true",
        help="measure motion sample rate without opening the camera or saving data",
    )
    checks.add_argument(
        "--check-route",
        action="store_true",
        help="check selected route geometry once in memory over USB, without recording",
    )
    checks.add_argument(
        "--inspect-route",
        action="store_true",
        help="view sampled route coordinates temporarily in Terminal, without recording",
    )
    checks.add_argument(
        "--sample-route",
        action="store_true",
        help="check route samples in memory during USB recording, without saving them",
    )
    args = parser.parse_args()
    if (args.check_route or args.inspect_route or args.sample_route) and not args.usb:
        parser.error("route sampling requires --usb")
    try:
        gps_test = vars(args).pop("check_gps")
        motion_test = vars(args).pop("check_motion")
        preview = vars(args).pop("inspect_route")
        if vars(args).pop("check_route") or preview:
            check_route(args.gps_port, preview=preview)
        elif gps_test or motion_test:
            if args.gps_port is None:
                parser.error("sensor checks cannot be used with --camera-only")
            check = check_motion if motion_test else check_gps
            check(args.gps_port, usb=args.usb)
        else:
            record_drive(**vars(args))
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        raise SystemExit(f"Recording failed: {error}") from error


if __name__ == "__main__":
    main()
