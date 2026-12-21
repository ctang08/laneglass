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

from osm_route import DEFAULT_TILES, LaneLookup, RoadCoverageError, plan
from planned_route import Navigator, PlannedRoute
from replay_navigation import Camera, draw
from lane_guidance import PaintTracker, lane_context, lane_caption, limit_branch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "captures"))
from live_recording import recording
from record_drive import PhoneFrame, gps_fields, parse_motion, usb_forwarder, usb_packets
from auto_calibration import AutoCalibration, Reading, Sensors, TARGET_SECONDS

TITLE = "Carthing | USB preview"
WAITING = "Select a destination on iPhone"
COURSE = "Route ready  /  Waiting for a reliable GPS course"
MAX_SNAP_M = 300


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
    for endpoint, vertex, stop in (
        ("start", coords[0], origin),
        ("destination", coords[-1], target),
    ):
        distance = np.linalg.norm((np.asarray(vertex) - stop[::-1]) * route.scale)
        if distance > MAX_SNAP_M:
            raise RoadCoverageError(endpoint, distance)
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
    lanes: dict | None = None
    match: dict | None = None
    lens: dict | None = None
    calibration_motion: Reading | None = None


class LiveSession:
    """Single USB reader owns navigation state. The display only sees snapshots."""

    def __init__(self, submit, neural=False, tiles=DEFAULT_TILES):
        self.submit = submit
        self.neural = neural
        if neural:
            from nn.shared.road_graph import MotionNavigator

            self.nav = MotionNavigator()
        else:
            self.nav = Navigator()
        self.nav.lane_lookup = LaneLookup(tiles)
        self.revision = 0
        self.target = self.pending = self.fix = None
        self.message = "Waiting for destination subscription"
        self.gps = deque(maxlen=8)
        self.imu = deque(maxlen=300)
        self.last_stamp = -1
        self.off_route = deque(maxlen=3)
        self.retry_after = -math.inf
        self.route_error = None
        self.map_request = self.sent_revision = None
        self.camera_packet = None
        self.sensors = Sensors()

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
        self.route_error = None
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
        elif data.get("type") == "camera":
            self.camera_packet = data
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
                lat, lon, speed, course, _, _, stamp, _, accuracy, sigma, course_acc = (
                    self.gps.popleft()
                )
                t = gps_ns / 1e9
                if stamp <= self.last_stamp or t <= self.nav.last_fix:
                    continue
                self.last_stamp = stamp
                self.sensors.fix(t, speed, accuracy, sigma)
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
                self.sensors.motion(t, gyro, gravity, row[6])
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
                # Retain the selection. A better fix or a new graph can make
                # the same destination routable without another phone tap.
                if isinstance(exc, RoadCoverageError):
                    self.route_error = str(exc)
                    delay = 30 if exc.endpoint == "destination" else 5
                else:
                    self.route_error = "local routing failed"
                    delay = 10
                self.retry_after = t + delay
                self.message = f"No route - {self.route_error}  /  Auto-retry every {delay}s"
                return
            self.route_error = None
            if rerouting:
                if not self.better_route(route):
                    return
                self.revision += 1
                self.off_route.clear()
                route.geojson.setdefault("properties", {})["rerouted"] = True
            else:
                self.retry_after = -math.inf
            self.nav.set_route(route)
            print(f"Local route ready ({route.length:.0f} m).", flush=True)
        if self.target is None or self.pending is not None or self.nav.route is not None:
            return
        if t < self.retry_after:
            return
        if self.fix and 0 <= t - self.fix[0] <= 2 and 0 < self.fix[5] <= 15:
            self.pending = self.submit(self.fix[1:3], self.target)
            self.route_error = None
            self.message = "Calculating local route"
        else:
            self.message = "Waiting for accurate GPS"

    def snapshot(self, frame):
        received = time.monotonic()
        self.update_sensors(frame)
        t = frame.uptime_ns / 1e9
        self.update_route(t)
        nav = self.nav
        lens = None
        packet, self.camera_packet = self.camera_packet, None
        if packet and (packet.get("sequence"), packet.get("uptime_ns")) == (
            frame.sequence, frame.uptime_ns
        ):
            k = packet.get("intrinsics_px")
            rot = packet.get("rotation_deg")
            if (isinstance(k, list) and len(k) == 4
                and all(type(a) in (int, float) and 0 < a < 100000 for a in k)
                and type(rot) in (int, float) and math.isfinite(rot)):
                lens = dict(intrinsics_px=k, rotation_deg=rot)
        message = self.message
        ahead = None
        state = nav.status(t)
        if nav.route is not None:
            if state == "matched":
                ahead = nav.ahead(t)
                message = f"{nav.route.length - nav.progress:.0f} m remaining"
                if nav.wide_match:
                    message = "Multi-lane road  /  Short preview  /  " + message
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
        if self.neural and ahead is not None and not nav.wide_match:
            from nn.shared.road_graph import graph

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
            lane_context(nav, t),
            dict(
                status=state,
                route_error=self.route_error,
                wide=bool(nav.wide_match and state == "matched"),
                progress_m=float(nav.progress) if state == "matched" else None,
                separation_m=float(nav.separation) if math.isfinite(nav.separation) else None,
                heading_deg=math.degrees(nav.heading) % 360 if nav.heading is not None else None,
                gps_age_s=t - nav.last_fix if math.isfinite(nav.last_fix) else None,
                imu_age_s=t - nav.last_motion if math.isfinite(nav.last_motion) else None,
                accuracy_m=self.fix[5] if self.fix else None,
            ),
            lens,
            self.sensors.sample(t),
        )


def receive(port, tiles, stop, latest, record_render=None, neural=False):
    with usb_forwarder(port) as proxy, ThreadPoolExecutor(max_workers=1) as router:
        session = LiveSession(
            lambda a, b, **kw: router.submit(local_route, tiles, a, b, **kw), neural, tiles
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
    observation: dict | None = None


class Renderer:
    def __init__(self, camera, geometry_only, predictor=None, custom_mount=False, calibration=None):
        self.camera = camera
        self.custom_mount = custom_mount
        self.geometry_only = geometry_only
        self.predictor = predictor
        self.calibration = calibration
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
        observation = None
        if image.shape[1] < image.shape[0]:
            if self.calibration is not None:
                self.calibration.reset()
            status = "Rotate to landscape  /  " + status
            h, w = image.shape[:2]
            width = round(720 * w / h)
            portrait = cv2.resize(image, (width, 720), interpolation=cv2.INTER_AREA)
            image = np.full((720, 1280, 3), (36, 28, 21), np.uint8)
            left = (1280 - width) // 2
            image[:, left : left + width] = portrait
            self.paint = PaintTracker()
        else:
            context = snap.lanes or {}
            t = snap.frame.uptime_ns / 1e9
            camera, lens = self.camera, None
            calibration = None
            if self.calibration is not None:
                pose = self.calibration.update(image, snap.calibration_motion, snap.lens)
                calibration = self.calibration.report()
                if pose is not None:
                    camera, lens = pose
            alignment = (
                None
                if self.geometry_only
                else self.paint.update(self.count, image, snap.ahead, snap.speed, context, t)
            )
            path, mask = snap.ahead, None
            waiting = calibration is not None and calibration["state"] != "ready"
            if waiting:
                path = None
            elif self.predictor is not None and path is not None:
                prediction = self.predictor.update(image, snap)
                if prediction is None:
                    path = tuple(a[path[0] < 45] for a in path)
                    status = "Geometry fallback  /  " + status
                else:
                    from nn.ribbon_net import camera_with_tilt

                    path, mask = prediction
                    if self.predictor.auto_tilt and calibration is None:
                        camera = camera_with_tilt(camera, snap.pitch)
                    if snap.inputs is not None:
                        status = "NN TEST  /  " + (snap.maneuver or status)
            estimate = self.paint.estimate
            if not self.geometry_only:
                path = limit_branch(path, context, estimate)
            drawn = draw(image, camera, path, snap.progress, mask, alignment, intrinsics_px=lens)
            if waiting:
                status = f"Calibrating {int(calibration['suitable_s'])}/{TARGET_SECONDS:g}s"
                if calibration["reason"]:
                    status += "  /  " + calibration["reason"]
                if snap.ahead is None:
                    status += "  /  " + snap.status
            elif snap.ahead is not None and path is None:
                status = "Lane uncertain at split"
            elif snap.ahead is not None and not drawn:
                status = "Route outside camera view"
            observation = dict(
                paint_sampled=self.paint.last_sample == t, paint=self.paint.measurement,
                lane_estimate=estimate, ribbon_drawn=drawn,
            )
            if calibration is not None:
                observation["calibration"] = calibration
                if not waiting:
                    status = "Auto calibrated  /  " + status
            text = lane_caption(context, estimate)
            if text:
                scale = min(0.63, image.shape[1] / (22 * len(text)))
                for thickness, shade in ((4, 10), (1, 255)):
                    cv2.putText(image, text, (16, 77), cv2.FONT_HERSHEY_SIMPLEX,
                                scale, (shade,)*3, thickness, cv2.LINE_AA)
        self.count += 1
        if mode:
            status = mode + "   /   " + status
        caption(image, status)
        return Rendered(image, status, drawn, snap.received, observation)


def preview(args, camera, predictor=None, calibration=None):
    # Keep AppKit on the main thread. Drop older video if rendering falls
    # behind, while the USB worker keeps consuming every sensor event.
    latest = deque(maxlen=1)
    stop = threading.Event()
    count = displayed = 0
    start = time.monotonic()
    previous = last = None
    render = Renderer(camera, args.geometry_only, predictor, args.mount is not None, calibration)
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
                    became_ready = "Auto calibrated" in status and "Auto calibrated" not in (
                        previous or ""
                    )
                    if became_ready or (status != previous and not status.endswith("m remaining")):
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
    parser.add_argument(
        "--no-auto-calibration",
        action="store_true",
        help="skip automatic camera setup and use the original preview",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--geometry-only", action="store_true", help="skip lane paint alignment")
    parser.set_defaults(neural=False)
    if find_spec("nn.ribbon_predict"):
        modes.add_argument(
            "--neural", action="store_true", help="local RibbonNet 0.0 and vehicle masking"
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
    auto = args.mount is None and not args.no_auto_calibration
    if auto and not Path(__file__).with_name("yolop-640-640.onnx").is_file():
        print("No YOLOP weights. Automatic calibration unavailable. Using default geometry.")
        auto = False
    predictor = None
    if args.neural:
        if not find_spec("torch"):
            parser.error("Install nn/requirements.txt first.")
        from nn.ribbon_predict import LivePredictor

        predictor = LivePredictor(auto_tilt=args.mount is None and not auto)
    with closing(predictor) if predictor else nullcontext(), ThreadPoolExecutor(
        max_workers=1
    ) as pool:
        calibration = AutoCalibration(camera, pool) if auto else None
        preview(args, camera, predictor, calibration)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, cv2.error) as error:
        raise SystemExit(f"Live preview failed: {error}") from error
