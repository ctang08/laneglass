"""Build a local OpenStreetMap graph and plan a driving route with Valhalla."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TILES = ROOT / "maps" / "tiles"


def first_fix(drive):
    """Only the starting position is needed to route to a chosen destination."""
    if not drive.is_dir():
        drive = ROOT / "captures" / "drives" / drive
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
                result.append(choice)
        # Valhalla restarts geometry_index at zero on each leg.
        offset += leg["steps"][-1]["intersections"][-1]["geometry_index"]
    return result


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
    return {
        "type": "Feature",
        "geometry": route["geometry"],
        "properties": {
            "source": "Valhalla auto",
            "attribution": "© OpenStreetMap contributors",
            "license": "https://www.openstreetmap.org/copyright",
            "junctions": junctions(route),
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
