"""Build a local OpenStreetMap graph and plan a driving route with Valhalla."""

import argparse
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path

from drive_paths import resolve_drive

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TILES = ROOT / "maps" / "tiles"


class RoadCoverageError(ValueError):
    """The local graph could not match a requested point to a nearby driving road."""

    def __init__(self, endpoint, distance=None):
        self.endpoint = endpoint
        self.distance = distance
        if distance is None:
            super().__init__(f"no mapped road near {endpoint}")
        else:
            super().__init__(f"map match is {distance:.0f} m from {endpoint}")


class LaneLookup:
    """Check the competing roads at a GPS fix, using the same local routing tiles."""

    def __init__(self, tiles=DEFAULT_TILES):
        self.tiles = tiles
        self.engine = None

    def __call__(self, route, lat, lon, heading, progress):
        # Called only for borderline fixes. Reuse one actor on the navigation
        # thread, separate from the worker that calculates routes.
        if self.tiles is None or not self.tiles.is_dir():
            return 0
        try:
            if self.engine is None:
                import valhalla

                config = valhalla.get_config(tile_extract="", tile_dir=self.tiles)
                self.engine = valhalla.Actor(config)
            point = dict(
                lat=lat,
                lon=lon,
                radius=25,
                heading=round(math.degrees(heading)) % 360,
                heading_tolerance=25,
            )
            result = self.engine.locate(dict(locations=[point], costing="auto", verbose=True))
            edges = sorted(result[0]["edges"], key=lambda e: e["distance"])
            nearest = edges[0]
            road = nearest["edge"]
            if road["classification"]["classification"] not in ("motorway", "trunk", "primary"):
                return 0

            # A closer ramp or a parallel road can have exactly the same
            # bearing. Check the snapped point against the original plan.
            for edge in edges:
                if edge["distance"] > nearest["distance"] + 3:
                    break
                kind = edge["edge"]["classification"]
                if kind["use"] != "road" or kind["link"]:
                    return 0
                match = route.match(
                    edge["correlated_lon"], edge["correlated_lat"], heading, progress
                )
                if match is None or match[1] > 1.5 or abs(match[0] - progress) > 12:
                    return 0
                if math.cos(math.radians(edge["heading"]) - heading) < math.cos(math.radians(20)):
                    return 0
            count = road["lane_count"]
            return count if type(count) is int else 0
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError):
            # A missing optional map or an unsuccessful lookup never expands a match.
            return 0


def first_fix(drive):
    """Only the starting position is needed to route to a chosen destination."""
    drive = resolve_drive(drive)
    with (drive / "gps.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream), None)
        if row is None:
            raise ValueError("Empty GPS log")
        return float(row["latitude"]), float(row["longitude"])


def build(pbf, tiles):
    import valhalla

    if not pbf.is_file():
        raise ValueError(f"No extract at {pbf}")
    if tiles.exists():
        raise ValueError(f"{tiles} already exists. Use a new --tiles directory.")
    tiles.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tiles.parent) as tmp:
        graph = Path(tmp) / "tiles"
        graph.mkdir()
        config = valhalla.get_config(tile_extract="", tile_dir=graph, verbose=True)
        config["mjolnir"].update(include_bicycle=False, include_pedestrian=False)
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(config))
        tool = valhalla.PYVALHALLA_DIR / "bin" / "valhalla_build_tiles"
        subprocess.run([tool, "-j", "4", "-c", path.resolve(), pbf.resolve()], cwd=tmp, check=True)
        graph.rename(tiles)


def junctions(route):
    """Keep directed intersection arms and the selected exit along the full route."""
    result = []
    offset = 0
    for leg in route["legs"]:
        for step in leg["steps"]:
            maneuver = step["maneuver"]
            for i, node in enumerate(step["intersections"]):
                if "in" not in node or "out" not in node:
                    continue
                choice = {
                    "vertex": offset + node["geometry_index"],
                    "incoming": node["in"],
                    "outgoing": node["out"],
                    "bearings": node["bearings"],
                    "allowed": node["entry"],
                }
                if i == 0:
                    choice.update(kind=maneuver["type"], modifier=maneuver.get("modifier", ""))
                if node.get("lanes"):
                    # Router order is left to right on the incoming approach.
                    # Keep all the arrows, including valid but non-preferred lanes.
                    choice["lanes"] = node["lanes"]
                result.append(choice)
        # Valhalla restarts geometry_index at zero on each leg.
        offset += leg["steps"][-1]["intersections"][-1]["geometry_index"]
    return result


def lane_sections(engine, coords):
    """Read directional widths on the exact planned edges, never on the driven trace."""
    try:
        trace = engine.trace_attributes(
            dict(shape=[dict(lon=x, lat=y) for x, y in coords],
                 costing="auto", shape_match="edge_walk")
        )
        sections = []
        end = 0
        for edge in trace["edges"]:
            if edge["begin_shape_index"] != end:
                return []
            end = edge["end_shape_index"]
            # A total across both directions cannot identify a driver's lane.
            count = edge.get("lane_count")
            if edge.get("traversability") == "forward" and type(count) is int and count > 0:
                sections.append(dict(start=edge["begin_shape_index"], end=end, count=count))
        return sections if end == len(coords) - 1 else []
    except (RuntimeError, ValueError, KeyError, TypeError, IndexError, OSError):
        # Lane metadata is optional. Never lose the route if an edge walk fails.
        return []


def plan(tiles, stops, *, heading=None):
    import valhalla

    if not tiles.is_dir():
        raise ValueError(f"Build the local routing tiles first. Missing {tiles}")
    locations = []
    for lat, lon in stops:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Expected latitude then longitude in degrees")
        locations.append({"lat": lat, "lon": lon, "type": "break"})
    if heading is not None:
        # Prefer the carriageway we are travelling on after a missed exit.
        locations[0].update(heading=round(heading) % 360, heading_tolerance=45)
    engine = valhalla.Actor(valhalla.get_config(tile_extract="", tile_dir=tiles))
    try:
        route = engine.route(
            {
                "locations": locations,
                "costing": "auto",
                "format": "osrm",
                "shape_format": "geojson",
                "overview": "full",
                "steps": True,
            }
        )["routes"][0]
    except valhalla.ValhallaError as exc:
        if exc.code == 171:  # No suitable road. Identify which stop failed without logging it.
            matches = engine.locate(dict(locations=locations, costing="auto"))
            for i, match in enumerate(matches):
                if not match.get("edges"):
                    endpoint = {0: "start", len(locations) - 1: "destination"}.get(i, "waypoint")
                    raise RoadCoverageError(endpoint) from exc
        raise
    return {
        "type": "Feature",
        "geometry": route["geometry"],
        "properties": {
            "source": "Valhalla auto",
            "attribution": "© OpenStreetMap contributors",
            "license": "https://www.openstreetmap.org/copyright",
            "junctions": junctions(route),
            "lane_sections": lane_sections(engine, route["geometry"]["coordinates"]),
            "stops": locations,
            "distance_m": round(route["distance"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path, default=DEFAULT_TILES)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build").add_argument("pbf", type=Path)
    route = sub.add_parser("plan")
    origin = route.add_mutually_exclusive_group(required=True)
    pair = dict(type=float, nargs=2, metavar=("LAT", "LON"))
    origin.add_argument("--start", **pair)
    origin.add_argument("--from-drive", type=Path, help="use the first GPS fix of this capture")
    route.add_argument(
        "--via", action="append", **pair, help="optional stop, repeat in travel order"
    )
    route.add_argument("--end", required=True, **pair)
    route.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.pbf, args.tiles)
        print(f"Built {args.tiles}")
    else:
        start = args.start or first_fix(args.from_drive)
        feature = plan(args.tiles, [start, *(args.via or []), args.end])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(feature, indent=2, ensure_ascii=False) + "\n")
        print(
            f"Saved {args.output} ({feature['properties']['distance_m']} m, © OpenStreetMap contributors)"
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Routing failed: {error}") from error
