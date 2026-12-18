"""Local road geometry and forward-only sensor updates for planned-route replay."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class PlannedRoute:
    """A fixed path, parameterized by metres along its OSM centerline."""

    @classmethod
    def load(cls, path):
        return cls.from_geojson(json.loads(path.read_text()))

    @classmethod
    def from_geojson(cls, obj):
        geometry = obj["geometry"] if obj.get("type") == "Feature" else obj
        if geometry.get("type") != "LineString":
            raise ValueError("Expected a GeoJSON LineString or LineString feature")
        route = cls(geometry["coordinates"])
        route.geojson = obj
        return route

    def __init__(self, coords):
        coords = np.asarray(coords, dtype=float)
        if (
            coords.ndim != 2
            or coords.shape[1] != 2
            or len(coords) < 2
            or not np.all(np.abs(coords) <= [180, 90])
        ):
            raise ValueError("Expected finite [longitude, latitude] pairs")
        self.geojson = {"type": "LineString", "coordinates": coords.tolist()}
        self.origin = coords[0]
        self.scale = np.array([111320 * math.cos(math.radians(self.origin[1])), 111132])
        points = (coords - self.origin) * self.scale
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.01]
        points = points[keep]
        if len(points) < 2:
            raise ValueError("Route has no length")
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.dist = np.r_[0.0, np.cumsum(lengths)]
        # Valhalla indexes the original vertices, including duplicated stops.
        self.vertex_dist = self.dist[np.cumsum(keep) - 1]
        self.start = points[:-1]
        self.unit = np.diff(points, axis=0) / lengths[:, None]
        self.bearing = np.arctan2(*self.unit.T)
        self.length = self.dist[-1]
        # Round map vertices in distance space. Only the map, never sensor
        # data, is sampled on both sides of a bend.
        self.s = np.arange(0.0, self.length + 0.5, 0.5)
        kernel = np.exp(-0.5 * (np.arange(-45, 46) / 15.0) ** 2)
        dense = np.column_stack([np.interp(self.s, self.dist, a) for a in points.T])
        padded = np.pad(dense, ((45, 45), (0, 0)), mode="reflect", reflect_type="odd")
        self.xy = np.column_stack(
            [np.convolve(a, kernel / kernel.sum(), mode="valid") for a in padded.T]
        )

    def match(self, lon, lat, heading, expected, reacquire=False):
        """Prefer nearby progress and travel direction over the opposite leg of a loop."""
        rel = ([lon, lat] - self.origin) * self.scale - self.start
        offset = np.clip((rel * self.unit).sum(axis=1), 0, np.diff(self.dist))
        separation = np.linalg.norm(rel - self.unit * offset[:, None], axis=1)
        progress = self.dist[:-1] + offset
        error = abs(wrap(self.bearing - heading))
        score = separation + 6 * (1 - np.cos(error))
        if expected is not None:
            jump = progress - expected
            score += np.minimum(abs(jump) * 0.26, 15.0)
            if not reacquire:
                score[(jump < -18) | (jump > 35)] = np.inf
        j = np.argmin(score)
        if not np.isfinite(score[j]):
            return None
        return progress[j], separation[j], error[j]

    def ahead(self, progress, heading, lookahead=45.0):
        """Return map samples relative to a vehicle snapped to this road."""
        if self.length - progress < 3:
            return None
        s = np.arange(0, min(self.length - progress, lookahead), 0.25)
        east, north = [np.interp(s + progress, self.s, a) for a in self.xy.T]
        # A car cannot follow the map's point corners. Integrate the smoothed
        # tangent at full arc length, blending from the measured heading in
        # the first few metres instead of snapping sideways on turn entry.
        de, dn = np.diff(east), np.diff(north)
        angle = np.unwrap(wrap(np.arctan2(de, dn) - heading))
        angle -= angle[0] * np.exp(-s[1:] / 11.0)
        # Never join two overlapping legs across a U-turn.
        turns = np.flatnonzero((np.hypot(de, dn) < 0.065) | (abs(angle) > 2.15))
        if len(turns):
            if turns[0] < 12:
                return None
            angle = angle[: turns[0]]
            s = s[: len(angle) + 1]
        ds = np.diff(s)
        return (
            s,
            np.r_[0.0, np.cumsum(ds * np.sin(angle))],
            np.r_[0.0, np.cumsum(ds * np.cos(angle))],
        )


@dataclass
class Navigator:
    route: PlannedRoute | None = None
    heading: float | None = None
    progress: float | None = None
    speed: float = 0.0
    separation: float = math.inf
    last_fix: float = -math.inf
    last_motion: float = -math.inf
    missed: int = 0
    correction: float = 0.0
    course_error: float = 0.0
    position: tuple | None = None
    lane_lookup: Callable | None = None
    wide_match: bool = False

    def set_route(self, route):
        """Keep the physical heading when changing plans, including at a stop."""
        self.route = route
        self.progress = None
        self.separation = math.inf
        self.missed = 0
        self.correction = 0.0
        self.wide_match = False
        # A plan can arrive between fixes. Match it to the last position
        # without feeding a second course update into the motion estimator.
        if self.position is not None:
            self._match(*self.position, recover=True)

    def motion(self, t, rate, accel, gravity_z=None):
        dt = min(0.1, t - self.last_motion)
        self.last_motion = t
        if self.heading is None or dt <= 0:
            return
        # Fuse gyro with gradual course corrections. Do not let GPS wander
        # change the heading or advance the route while waiting at a light.
        change = self.course_error * (1 - math.exp(-dt / 0.55))
        self.course_error -= change
        self.heading = wrap(self.heading + rate * dt + change)
        if self.progress is None or t - self.last_fix > 2.0 or self.missed:
            return
        if self.speed > 0:
            self.speed = max(0.0, self.speed + np.clip(accel, -6.0, 5.0) * dt)
            step = self.speed * dt
            adjust = max(-step, self.correction * (1 - math.exp(-dt / 0.42)))
            self.correction -= adjust
            self.progress = min(self.route.length, self.progress + step + adjust)

    def fix(self, t, lat, lon, speed, course, accuracy, course_accuracy):
        stale = t - self.last_fix > 2.5
        if not (0 < accuracy <= 15 and speed >= 0 and abs(lat) <= 90 and abs(lon) <= 180):
            self.position = None
            self.wide_match = False
            self.missed += 1
            return
        self.last_fix = t
        moving = speed >= 1.0
        reliable = speed >= 2.5 and 0 <= course < 360 and 0 <= course_accuracy <= 30
        if reliable:
            angle = math.radians(course)
            if self.heading is None or stale:
                self.heading = angle
                self.course_error = 0.0
            else:
                # GPS course trails rotation during a turn.
                delta = wrap(angle - self.heading)
                self.course_error = 0.32 * np.clip(delta, -0.22, 0.22)
                reliable = abs(delta) <= math.radians(20)
        self.speed = speed if moving else 0.0
        self.position = (lat, lon, accuracy)
        self._match(*self.position, recover=stale or self.missed >= 3, reliable=reliable)

    @staticmethod
    def match_limit(accuracy):
        return min(13.0, max(8.0, 2.5 * accuracy))

    def _same_road(self, lat, lon, accuracy, match, reliable):
        """Continue an established match across lanes, never acquire by width alone."""
        progress, distance, angle = match
        if (
            self.lane_lookup is None
            or self.progress is None
            or self.missed
            or accuracy > 8
            or angle > math.radians(12)
            or abs(progress - self.progress) > 12
            or distance > min(20, self.separation + 5)
            or not (reliable or (self.wide_match and self.speed < 2.5))
        ):
            return False
        # A highway exit can initially look parallel to the through lanes.
        for junction in self.route.geojson.get("properties", {}).get("junctions", []):
            if junction.get("kind") in (
                "fork",
                "keep",
                "off ramp",
                "on ramp",
                "merge",
                "turn",
                "end of road",
            ):
                vertex = junction["vertex"]
                if (
                    0 <= vertex < len(self.route.vertex_dist)
                    and abs(self.route.vertex_dist[vertex] - progress) < 50
                ):
                    return False
        lanes = self.lane_lookup(self.route, lat, lon, self.heading, progress)
        # Heuristic allowance for half the mapped road width, capped above.
        return lanes >= 2 and distance <= 8 + 1.8 * lanes

    def _match(self, lat, lon, accuracy, recover, reliable=False):
        if self.heading is None or self.route is None:
            return
        match = self.route.match(lon, lat, self.heading, self.progress, recover)
        outside = match is not None and match[1] > self.match_limit(accuracy)
        self.wide_match = (
            outside and not recover and self._same_road(lat, lon, accuracy, match, reliable)
        )
        self.separation = math.inf if match is None else match[1]
        if match is None or (outside and not self.wide_match) or match[2] > 1.4:
            self.missed += 1
            return
        self.missed = 0
        if self.progress is None or recover:
            self.progress = match[0]
            self.correction = 0.0
        elif self.speed > 0:
            self.correction = np.clip(match[0] - self.progress, -6.0, 6.0)
        else:
            self.correction = 0.0

    def status(self, t):
        if self.route is None:
            return "no route"
        if self.heading is None:
            return "waiting for course"
        if t - self.last_fix > 2.0 or t - self.last_motion > 0.25:
            return "stale sensors"
        if self.missed or self.progress is None:
            return "unmatched"
        if self.route.length - self.progress < 3:
            return "end of route"
        return "matched"

    def ahead(self, t, lookahead=45.0):
        if self.status(t) == "matched":
            # Follow the road's shape from the car, without steering the
            # ribbon back toward the map centerline or implying a lane change.
            return self.route.ahead(
                self.progress, self.heading, 25.0 if self.wide_match else lookahead
            )
        return None
