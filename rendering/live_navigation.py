"""Live iPhone USB preview with a local OSM route. Optional synchronized drive recording."""

import argparse
import json
import math
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from osm_route import DEFAULT_TILES, plan
from planned_route import Navigator, PlannedRoute
from replay_navigation import Camera, draw
from replay_planned import PaintTracker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "captures"))
from live_recording import recording
from record_drive import PhoneFrame, gps_fields, parse_motion, usb_forwarder, usb_packets

TITLE = "Carthing | USB preview"
WAITING = "Select a destination on iPhone"
COURSE = "Waiting for a reliable GPS course"


def destination(data):
    point = data["point"]
    if point is None:
        return None
    lat, lon = point["latitude"], point["longitude"]
    if any(type(v) not in (int, float) for v in (lat, lon)) or not (
        -90 <= lat <= 90 and -180 <= lon <= 180
    ):
        raise ValueError("Invalid destination")
    return lat, lon


def local_route(tiles, origin, target, *, heading=None):
    feature = plan(tiles, [origin, target], heading=heading)
    coords = feature["geometry"]["coordinates"]
    # Retain the OSM road geometry and attribution, not the requested place.
    feature["properties"].pop("stops", None)
    route = PlannedRoute.from_geojson(feature)
    for vertex, stop in zip((coords[0], coords[-1]), (origin, target)):
        if np.linalg.norm((np.asarray(vertex) - stop[::-1]) * route.scale) > 300:
            raise ValueError("No nearby road in the installed map")
    return route


@dataclass
class Snapshot:
    frame: PhoneFrame
    status: str
    progress: float
    speed: float
    ahead: tuple | None
    revision: int
    received: float
    route: dict | None
    inputs: tuple | None = None
    maneuver: str = ""
    pitch: float | None = None


class LiveSession:
    """Single USB reader owns navigation state. The display only sees snapshots."""

    def __init__(self, submit, neural=False):
        self.submit = submit
        self.neural = neural
        if neural:
            from nn.ribbon_net import MotionNavigator

            self.nav = MotionNavigator()
        else:
            self.nav = Navigator()
        self.revision = 0
        self.target = self.pending = self.fix = None
        self.message = "Waiting for destination subscription"
        self.gps = deque(maxlen=8)
        self.imu = deque(maxlen=300)
        self.last_stamp = -1
        self.off_route = deque(maxlen=3)
        self.retry_after = -math.inf
        self.map_request = self.sent_revision = None

    def select(self, target, map_request=None):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None
        self.revision += 1
        self.target = target
        self.map_request = map_request
        self.nav.set_route(None)
        self.off_route.clear()
        self.retry_after = -math.inf
        self.message = WAITING if target is None else "Waiting for accurate GPS"

    def map_reply(self):
        """Only new phone clients request the active OSM line for their map."""
        if (
            type(self.map_request) is not int
            or self.sent_revision == self.revision
            or self.nav.route is None
        ):
            return None
        self.sent_revision = self.revision
        feature = self.nav.route.geojson
        points = feature.get("geometry", feature)["coordinates"]
        # Bound USB messages for very long routes. Recording keeps every vertex.
        if len(points) > 2048:
            points = [points[i] for i in np.linspace(0, len(points) - 1, 2048, dtype=int)]
        data = json.dumps(
            {
                "request": self.map_request,
                "points": points,
                "rerouted": feature.get("properties", {}).get("rerouted", False),
            },
            separators=(",", ":"),
        ).encode()
        return b"L" + len(data).to_bytes(4, "big") + data

    def packet(self, line):
        if not line:
            return
        data = json.loads(line)
        if not isinstance(data, dict) or data.get("version") != 1:
            return
        if data.get("type") == "destination":
            self.select(destination(data), data.get("map_request"))
        elif data.get("type") == "gps":
            row = gps_fields(data)
            if row:
                self.gps.append(row)
        elif data.get("type") == "imu":
            self.imu.append(parse_motion(data))

    def update_sensors(self, frame):
        # A JPEG often arrives after newer IMU samples. Hold those until
        # their capture time and map GPS Unix time onto phone uptime.
        offset = frame.phone_unix_ns - frame.uptime_ns
        while self.gps or self.imu:
            gps_ns = self.gps[0][6] * 1_000_000 - offset if self.gps else math.inf
            imu_ns = self.imu[0][2] if self.imu else math.inf
            if min(gps_ns, imu_ns) > frame.uptime_ns:
                break
            if gps_ns <= imu_ns:
                lat, lon, speed, course, _, _, stamp, _, accuracy, _, course_acc = (
                    self.gps.popleft()
                )
                t = gps_ns / 1e9
                if stamp <= self.last_stamp or t <= self.nav.last_fix:
                    continue
                self.last_stamp = stamp
                self.fix = (
                    t,
                    lat,
                    lon,
                    speed if speed is not None else math.nan,
                    course if course is not None else math.nan,
                    accuracy,
                    course_acc if course_acc is not None else math.nan,
                )
                self.nav.fix(*self.fix)
            else:
                row = self.imu.popleft()
                t = imu_ns / 1e9
                if t <= self.nav.last_motion:
                    continue
                gyro, gravity = row[7:10], row[10:13]
                rate = sum(a * b for a, b in zip(gyro, gravity)) / max(math.hypot(*gravity), 1.0)
                self.nav.motion(t, rate, row[6], gravity[2])

    def check_deviation(self, t):
        """Count independent, recent GPS fixes, never video frames or drift at rest."""
        if self.nav.status(t) != "unmatched" or self.fix is None:
            self.off_route.clear()
            return False
        stamp, lat, lon, speed, course, accuracy, course_acc = self.fix
        route = self.nav.route
        here = (np.array([lon, lat]) - route.origin) * route.scale
        if not (
            0 <= t - stamp <= 2
            and speed >= 2.5
            and 0 < accuracy <= 10
            and 0 <= course < 360
            and 0 <= course_acc <= 30
            and np.linalg.norm(here - route.xy[-1]) > 25
        ):
            self.off_route.clear()
            return False
        if self.off_route and stamp - self.off_route[-1] > 2.5:
            self.off_route.clear()
        # Also work with GPS receivers that deliver more than one fix/s.
        if not self.off_route or stamp - self.off_route[-1] >= 0.75:
            self.off_route.append(stamp)
        return len(self.off_route) == self.off_route.maxlen

    def better_route(self, candidate):
        # Compare both plans at the newest position, without the old
        # progress constraint. A lateral offset alone can be a wide road.
        _, lat, lon, _, _, accuracy, _ = self.fix
        args = (lon, lat, self.nav.heading, None)
        _, old_distance, old_angle = self.nav.route.match(*args)
        _, distance, angle = candidate.match(*args)
        return (
            distance <= self.nav.match_limit(accuracy)
            and angle <= math.radians(45)
            and (old_distance - distance >= max(4.0, accuracy) or old_angle > 1.4)
        )

    def update_route(self, t):
        rerouting = self.nav.route is not None
        if rerouting:
            if not self.check_deviation(t):
                # The car rejoined, or the evidence expired while routing.
                if self.pending is not None:
                    self.pending.cancel()
                    self.pending = None
                return
            if self.pending is None and t >= self.retry_after:
                self.pending = self.submit(self.fix[1:3], self.target, heading=self.fix[4])
                self.retry_after = t + 15
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            try:
                route = future.result()
            except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
                print(f"Local routing failed: {exc}", flush=True)
                if rerouting:
                    return  # Keep the original destination and retry after cooldown.
                self.message = "No route - check map coverage or change destination"
                self.target = None
                return
            if rerouting:
                if not self.better_route(route):
                    return
                self.revision += 1
                self.off_route.clear()
                route.geojson.setdefault("properties", {})["rerouted"] = True
            self.nav.set_route(route)
            print(f"Local route ready ({route.length:.0f} m).", flush=True)
        if self.target is None or self.pending is not None or self.nav.route is not None:
            return
        if self.fix and t - self.fix[0] <= 2 and 0 < self.fix[5] <= 15:
            self.pending = self.submit(self.fix[1:3], self.target)
            self.message = "Calculating local route"

    def snapshot(self, frame):
        received = time.monotonic()
        self.update_sensors(frame)
        t = frame.uptime_ns / 1e9
        self.update_route(t)
        nav = self.nav
        message = self.message
        ahead = None
        if nav.route is not None:
            state = nav.status(t)
            if state == "matched":
                ahead = nav.ahead(t)
                message = f"{nav.route.length - nav.progress:.0f} m remaining"
            else:
                message = {
                    "waiting for course": COURSE,
                    "unmatched": (
                        "Recalculating route"
                        if self.pending is not None
                        else "Checking route and GPS"
                    ),
                    "stale sensors": "Waiting for fresh GPS and motion",
                    "end of route": "End of planned route",
                }[state]
        inputs, hint = None, ""
        if self.neural and ahead is not None:
            from nn.ribbon_net import graph

            nodes, arms, hint = graph(nav.route, nav.progress, nav.heading, ahead)
            inputs = nodes, arms, nav.window(t)
        return Snapshot(
            frame,
            message,
            nav.progress or 0.0,
            nav.speed,
            ahead,
            self.revision,
            received,
            nav.route.geojson if nav.route else None,
            inputs,
            hint,
            nav.pitch() if self.neural else None,
        )


def receive(port, tiles, stop, latest, record_render=None, neural=False):
    with usb_forwarder(port) as proxy, ThreadPoolExecutor(max_workers=1) as router:
        session = LiveSession(
            lambda a, b, **kw: router.submit(local_route, tiles, a, b, **kw), neural
        )
        sink = recording(record_render, latest) if record_render else nullcontext(None)
        with closing(
            usb_packets(port, proxy, video=True, destination=True, map_reply=session.map_reply)
        ) as packets, sink as save:
            for event in packets:
                if stop.is_set():
                    return
                now = time.monotonic_ns()
                if isinstance(event, PhoneFrame):
                    snap = session.snapshot(event)
                    if save:
                        save(now, snap)
                    else:
                        latest.append(snap)
                else:
                    session.packet(event)
                    if save:
                        save(now, event)


def caption(image, text):
    cv2.rectangle(image, (0, 0), (image.shape[1], 48), (32, 25, 16), -1)
    cv2.putText(
        image,
        "USB PREVIEW   /   " + text,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (244, 240, 232),
        1,
        cv2.LINE_AA,
    )
    for width, shade in ((4, 15), (1, 255)):
        cv2.putText(
            image,
            "(c) OpenStreetMap contributors   /   Experimental preview",
            (16, image.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (shade,) * 3,
            width,
            cv2.LINE_AA,
        )


@dataclass
class Rendered:
    image: np.ndarray
    status: str
    drawn: bool
    received: float


class Renderer:
    def __init__(self, camera, geometry_only, predictor=None):
        self.camera = camera
        self.geometry_only = geometry_only
        self.predictor = predictor
        self.count = 0
        self.revision = None
        self.last = -math.inf
        self.paint = PaintTracker()

    def __call__(self, snap, image, mode=""):
        if self.revision != snap.revision or snap.received - self.last > 0.5:
            self.revision = snap.revision
            self.paint = PaintTracker()
        self.last = snap.received
        status = snap.status
        drawn = False
        if image.shape[1] < image.shape[0]:
            status = "Rotate to landscape  /  " + status
            h, w = image.shape[:2]
            width = round(720 * w / h)
            portrait = cv2.resize(image, (width, 720), interpolation=cv2.INTER_AREA)
            image = np.full((720, 1280, 3), (36, 28, 21), np.uint8)
            left = (1280 - width) // 2
            image[:, left : left + width] = portrait
            self.paint = PaintTracker()
        else:
            alignment = (
                None
                if self.geometry_only
                else self.paint.update(self.count, image, snap.ahead, snap.speed)
            )
            camera = self.camera
            path, mask = snap.ahead, None
            if self.predictor is not None and path is not None:
                prediction = self.predictor.update(image, snap)
                if prediction is None:
                    path = tuple(a[path[0] < 45] for a in path)
                    status = "Geometry fallback  /  " + status
                else:
                    from nn.ribbon_net import camera_with_tilt

                    path, mask = prediction
                    if self.predictor.auto_tilt:
                        camera = camera_with_tilt(camera, snap.pitch)
                    status = "NN TEST  /  " + (snap.maneuver or status)
            drawn = draw(image, camera, path, snap.progress, mask, alignment)
            if snap.ahead is not None and not drawn:
                status = "Route outside camera view"
        self.count += 1
        if mode:
            status = mode + "   /   " + status
        caption(image, status)
        return Rendered(image, status, drawn, snap.received)


def preview(args, camera, predictor=None):
    # Keep AppKit on the main thread. Drop older video if rendering falls
    # behind, while the USB worker keeps consuming every sensor event.
    latest = deque(maxlen=1)
    stop = threading.Event()
    count = displayed = 0
    start = time.monotonic()
    previous = last = None
    render = Renderer(camera, args.geometry_only, predictor)
    if not args.headless:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 1120, 630)
    with ThreadPoolExecutor(max_workers=1) as reader:
        worker = reader.submit(
            receive,
            args.port,
            args.tiles,
            stop,
            latest,
            render if args.record else None,
            predictor is not None,
        )
        try:
            while args.duration is None or time.monotonic() - start < args.duration:
                if worker.done():
                    worker.result()
                    break
                now = time.monotonic()
                image = None
                if latest:
                    item = latest.pop()
                    if now - item.received > 0.4:
                        continue
                    last = item.received
                    # When recording, the writer renders every frame before
                    # publishing the newest preview for the window.
                    result = item if args.record else render(item, item.frame.decode())
                    image, status = result.image, result.status
                    displayed += int(result.drawn)
                    count += 1
                elif last is None or now - last > 0.5:
                    status = "Waiting for iPhone video" if last is None else "Camera stream stalled"
                    if status != previous:
                        image = np.full((720, 1280, 3), (36, 28, 21), np.uint8)
                        caption(image, status)
                if image is not None:
                    if status != previous and not status.endswith("m remaining"):
                        print(status, flush=True)
                    previous = status
                    if not args.headless:
                        cv2.imshow(TITLE, image)
                if args.headless:
                    time.sleep(0.002)
                elif (
                    cv2.waitKey(5) in (27, ord("q"))
                    or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
        finally:
            stop.set()
            if not args.headless:
                cv2.destroyAllWindows()
            print(f"Previewed {count} frames, ribbon visible on {displayed}.")
            if not args.record:
                print("Preview only. No recording saved.")
        worker.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        action="store_true",
        help="save raw and rendered video, sensors and local routes under captures/drives",
    )
    parser.add_argument("--tiles", type=Path, default=DEFAULT_TILES)
    parser.add_argument("--port", type=int, default=10110)
    parser.add_argument("--mount", type=Path, help="camera geometry JSON")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--geometry-only", action="store_true", help="skip lane paint alignment")
    modes.add_argument(
        "--neural", action="store_true", help="experimental RibbonNet and vehicle masking"
    )
    parser.add_argument("--headless", action="store_true", help="check the stream without a window")
    parser.add_argument("--duration", type=float, help="optional test duration in seconds")
    args = parser.parse_args()
    if not 0 < args.port < 65536 or (args.duration is not None and not args.duration > 0):
        parser.error("Expected a valid port and positive duration.")
    if not args.tiles.is_dir():
        parser.error("Build the local map with rendering/osm_route.py first.")
    if not find_spec("valhalla"):
        parser.error("Install rendering/requirements-routing.txt first.")
    cv2.setNumThreads(1)
    camera = Camera(**(json.loads(args.mount.read_text()) if args.mount else {}))
    if args.neural:
        if not find_spec("torch"):
            parser.error("Install nn/requirements.txt first.")
        from nn.ribbon_predict import LivePredictor

        with closing(LivePredictor(auto_tilt=args.mount is None)) as predictor:
            preview(args, camera, predictor)
    else:
        preview(args, camera)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, cv2.error) as error:
        raise SystemExit(f"Live preview failed: {error}") from error
