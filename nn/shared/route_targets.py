"""Replay the recorded intent and limit weak supervision to trusted distances."""

import json

import numpy as np

from drive_paths import PREDICTIONS, drive_id
from osm_route import DEFAULT_TILES, plan
from planned_route import PlannedRoute
from replay_planned import frames, recorded_routes

from .road_graph import DISTANCES, MotionNavigator


def load_plan(drive, filename, *, lanes=False):
    folder = PREDICTIONS / drive_id(drive)
    path = drive / filename
    if not path.exists() and filename == "route.json" and not (drive / "routes.csv").exists():
        path = folder / "planned_route.geojson"
    feature = json.loads(path.read_text())
    props = feature.get("properties", {})
    # Legacy captures have only a polyline. Use routing metadata only when
    # the regenerated plan exactly matches every vertex, never the GPS trace.
    legacy = "junctions" not in props or (lanes and "lane_sections" not in props)
    if legacy and props.get("source") == "Valhalla auto":
        xy = feature["geometry"]["coordinates"]
        stops = [(p["lat"], p["lon"]) for p in props.get("stops", [])]
        if not stops:
            stops = [xy[0][::-1], xy[-1][::-1]]
        try:
            new = plan(DEFAULT_TILES, stops)
        except (ImportError, OSError, ValueError, RuntimeError):
            if not lanes:
                raise
            print(f"No local lane metadata for {filename}. Keeping the recorded plan.")
            return PlannedRoute.from_geojson(feature)
        if new["geometry"]["coordinates"] == xy:
            rebuilt = new["properties"]
            if "junctions" not in props:
                props["junctions"] = rebuilt["junctions"]
            if lanes:
                props["lane_sections"] = rebuilt["lane_sections"]
                by_vertex = {j["vertex"]: j for j in rebuilt["junctions"]}
                for j in props["junctions"]:
                    other = by_vertex.get(j["vertex"], {})
                    if "lanes" in other and all(
                        j.get(k) == other.get(k) for k in ("bearings", "incoming", "outgoing")
                    ):
                        j.setdefault("lanes", other["lanes"])
        else:
            print(f"Using path edges only for {drive.name}. Local routing differs.")
    return PlannedRoute.from_geojson(feature)


def timeline(drive, *, load=load_plan):
    if (drive / "routes.csv").exists():
        routes = recorded_routes(drive, load)
    else:
        routes = {0: load(drive, "route.json")}
    nav = MotionNavigator()
    for i, t in frames(drive, nav):
        if i in routes:
            nav.set_route(routes[i])
        yield i, t, nav


def trusted_distances(truth, indices, boundaries):
    """Mask future targets across a lost match or change of active plan.

    GPS is sampled around once a second. The car may already be taking
    another branch before the matcher notices. Back up two seconds or
    15 metres, whichever covers more distance. Only used for labels.
    """
    if not boundaries:
        return np.ones((len(indices), len(DISTANCES)), dtype=bool)
    before = np.interp(truth.time[boundaries] - 2.0, truth.time, truth.distance)
    cutoff = np.minimum(before, truth.distance[boundaries] - 15.0)
    next_change = np.searchsorted(boundaries, indices, side="right")
    remaining = np.r_[cutoff, np.inf][next_change] - truth.distance[indices]
    return DISTANCES <= remaining[:, None]


def reviewed_exclusions(path, name, revisions, frames, truth):
    """Only subtract route labels. A review cannot edit the plan or the driven path.

    Each inclusive event must belong to one drive and one recorded revision.
    exclude_from_frame is the first unreliable frame, even if the matcher
    continues reporting success. Keep shorter targets on earlier approaches.
    """
    excluded = np.zeros((len(frames), len(DISTANCES)), dtype=bool)
    if not path.is_file():
        return excluded
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        event = json.loads(raw)
        start, end = event["start_frame"], event["end_frame"]
        rev = event["revision"]
        cut = event.get("exclude_from_frame")
        if not (
            event["drive"] == name
            and all(type(value) is int for value in (start, end, rev))
            and 0 <= start <= end < len(revisions)
            and np.all(revisions[start : end + 1] == rev)
            and (cut is None or (type(cut) is int and start <= cut <= end))
        ):
            raise ValueError(f"Invalid drive, revision or frame range at {path}:{line}")
        if cut is None or truth is None:
            continue
        rows = (revisions[frames] == rev) & (frames <= end)
        remaining = truth.distance[cut] - truth.distance[frames[rows]]
        excluded[rows] |= DISTANCES >= remaining[:, None]
    return excluded
