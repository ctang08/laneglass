"""Transient USB route diagnostic. Only aggregate results leave the check."""

import json
import sqlite3
from contextlib import closing


def preview_points(db):
    """Page through the temporary table on the terminal's alternate screen."""
    size = 10
    offset = 0
    print("\033[?1049h", end="", flush=True)
    try:
        while True:
            rows = db.execute(
                "SELECT vertex, latitude, longitude FROM route_points ORDER BY vertex LIMIT ? OFFSET ?",
                (size + 1, offset),
            ).fetchall()
            print("\033[2J\033[HUSB route sample · temporary SQLite table\n")
            print("    Vertex      Latitude      Longitude")
            for index, lat, lon in rows[:size]:
                print(f"{index:10d}  {lat:12.7f}  {lon:13.7f}")
            action = (
                input("\n[n] next   [p] previous   [Enter] close and discard  ").strip().lower()
            )
            if action == "n" and len(rows) > size:
                offset += size
            elif action == "p":
                offset = max(0, offset - size)
            elif action != "n":
                return
    except EOFError:
        return
    finally:
        print("\033[?1049l", end="", flush=True)


def check_geometry(message, *, preview=False):
    """Validate the indexed sample and query it in an isolated RAM database."""
    total = message.get("total")
    points = message.get("points")
    if type(total) is not int or not 0 <= total < 2**31 or total == 1:
        raise ValueError("invalid polyline size")
    if not isinstance(points, list) or len(points) != min(total, 128):
        raise ValueError("incomplete sample")
    if not points:
        return None

    def vertices():
        for n, point in enumerate(points):
            if not isinstance(point, dict):
                raise ValueError("invalid vertex")
            index = point.get("index")
            lat, lon = point.get("latitude"), point.get("longitude")
            if type(index) is not int or index != n * (total - 1) // (len(points) - 1):
                raise ValueError("unexpected vertex order")
            if type(lat) not in (float, int) or not -90 <= lat <= 90:
                raise ValueError("invalid latitude")
            if type(lon) not in (float, int) or not -180 <= lon <= 180:
                raise ValueError("invalid longitude")
            yield index, lat, lon

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA temp_store = MEMORY")
        db.execute(
            "CREATE TABLE route_points (vertex INTEGER PRIMARY KEY, latitude REAL, longitude REAL)"
        )
        db.executemany("INSERT INTO route_points VALUES (?, ?, ?)", vertices())
        count, first, last = db.execute(
            "SELECT count(*), min(vertex), max(vertex) FROM route_points"
        ).fetchone()
        distinct = db.execute(
            "SELECT count(*) FROM (SELECT DISTINCT latitude, longitude FROM route_points)"
        ).fetchone()[0]
        if distinct < 2 or first != 0 or last != total - 1 or count != len(points):
            raise ValueError("missing endpoints or degenerate route")
        if preview:
            preview_points(db)
        return count, total, distinct


def route_replies(packet):
    if b'"route_sample"' not in packet:
        return
    for line in packet.splitlines():
        if b'"route_sample"' not in line:
            continue
        try:
            data = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict) and data.get("type") == "route_sample":
            yield data


def report_sample(data, *, preview=False):
    try:
        if type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("unsupported sample version")
        result = check_geometry(data, preview=preview)
    except (ValueError, sqlite3.Error) as error:
        raise RuntimeError(
            "Invalid route sample. Check the selected route and app version."
        ) from error
    if result is None:
        raise RuntimeError(
            "No route selected. In Carthing GPS, plan a route and tap Use this route."
        )
    count, total, distinct = result
    print(
        f"Route check passed: {count} of {total} vertices, {distinct} distinct positions, "
        "both endpoints verified. Temporary SQLite database closed.",
        flush=True,
    )


def check_during_drive(data):
    """Route diagnostics should never stop a sensor recording."""
    try:
        report_sample(data)
    except RuntimeError as error:
        print(f"Route check: {error}", flush=True)
