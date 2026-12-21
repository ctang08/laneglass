"""Prepare synchronized drive samples and report coverage without fitting a model."""

import argparse
import csv
import json
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from drive_paths import CAPTURES, drive_id, replay_drives
from lane_guidance import PaintTracker, lane_context
from trajectory import Trajectory

from .road_graph import ARMS, DISTANCES, HISTORY, HORIZON, N, graph, sample
from .vision import STRIDE, cache
from .route_targets import load_plan, reviewed_exclusions, timeline, trusted_distances


def tracklets(boxes, links):
    """Link only unambiguous overlapping boxes on adjacent samples, in image space."""
    ids = np.zeros(boxes.shape[:2], np.int32)
    serial = 0
    for i, row in enumerate(boxes):
        seen = np.flatnonzero(row[:, 4] > 0)
        if links[i] and len(seen):
            a = row[seen, None, :4]
            b = boxes[i-1, :, :4]
            overlap = np.minimum(a[..., 2:], b[:, 2:]) - np.maximum(a[..., :2], b[:, :2])
            area = np.maximum(overlap, 0).prod(axis=2)
            union = (a[..., 2:]-a[..., :2]).prod(axis=2) + (b[:, 2:]-b[:, :2]).prod(axis=1) - area
            candidates = area > 0.35 * union
            match = candidates & (candidates.sum(0) == 1) & (candidates.sum(1)[:, None] == 1)
            new, prev = np.nonzero(match)
            ids[i, seen[new]] = ids[i-1, prev]
        for j in seen:
            if not ids[i, j]:
                serial += 1
                ids[i, j] = serial
    return ids


def reviewed_lanes(path, frames, total):
    """Independent human labels, inclusive frame ranges. Zero means unreviewed."""
    labels = np.zeros((len(frames), 2), np.int16)
    if path.exists():
        last = -1
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                a, b, lane, count = (int(row[k]) for k in ("start_frame", "end_frame", "lane", "count"))
                if not (last < a <= b < total and 1 <= lane <= count <= 100):
                    raise ValueError(f"Invalid or overlapping lane annotation at frame {a}")
                labels[(a <= frames) & (frames <= b)] = lane, count
                last = b
    return labels


def read_log(stream, stamp, revision):
    row = json.loads(next(stream, "null"))
    if not row or row["revision"] != revision or any(
        row[k] != int(stamp[k]) for k in ("frame", "sequence", "uptime_ns")
    ):
        raise ValueError(f"Observation out of sync at frame {stamp['frame']}")
    return row


def build_samples(drive, *, perception, label_track=None):
    """Build the same inputs, targets and masks for preparation and fitting.

    Only preparation needs legacy video paint estimates and reviewed lanes.
    Both paths must process every change and logged match between samples.
    An optional offline label track can only tighten the route eligibility mask.
    """
    with (drive / "timestamps.csv").open(newline="") as stream:
        stamps = list(csv.DictReader(stream))
    frames = np.arange(0, len(stamps), STRIDE)
    n = len(frames)
    if not n:
        raise ValueError("Empty timestamps")
    changes = {}
    if (drive / "routes.csv").exists():
        with (drive / "routes.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                i = int(row["frame"])
                if not 0 <= i < len(stamps) or row["uptime_ns"] != stamps[i]["uptime_ns"] or i in changes:
                    raise ValueError(f"Invalid route change at frame {i}")
                changes[i] = int(row["revision"])
    revisions = np.zeros(len(stamps), dtype=np.int32)
    edges = [*sorted(changes), len(stamps)]
    for start, end in zip(edges, edges[1:]):
        revisions[start:end] = changes[start]
    warnings = []
    try:
        truth = Trajectory.load(drive)
    except (ValueError, OSError) as exc:
        if not perception:
            raise
        truth = None
        warnings.append(f"No driven targets. {exc}")

    def zeros(*shape, dtype=np.float32):
        return np.zeros((n, *shape), dtype)

    out = dict(frame=frames, seconds=zeros(dtype=np.float64), revision=zeros(dtype=np.int32),
               nodes=zeros(N, 8), arms=zeros(N, ARMS, 5), motion=zeros(HISTORY, 3),
               motion_valid=zeros(HISTORY, dtype=bool), speed=zeros(),
               driven_xy=zeros(N, 2), driven_valid=zeros(N, dtype=bool),
               matched=zeros(dtype=bool), lane_count=zeros(dtype=np.int16),
               lane_estimate=zeros(dtype=np.int16), paint_xy=zeros(2, 2),
               paint_valid=zeros(dtype=bool), decision=zeros(dtype="U48"),
               distance_m=zeros(), vertex=np.full(n, -1, np.int32),
               approach_count=zeros(dtype=np.int16), intrinsics_px=zeros(4),
               lens_valid=zeros(dtype=bool))
    paths = [None] * n
    contexts = []
    boundaries = []
    active = None
    log = drive / "observations.jsonl"
    logged = log.is_file()
    tracker = PaintTracker()
    with ExitStack() as stack:
        if logged:
            stream = stack.enter_context(log.open())
        elif perception:
            # Older drives have no camera calibration or live lane estimates.
            # Recompute only from original video and matching planned geometry.
            video = cv2.VideoCapture(str(drive / "video.mp4"))
            stack.callback(video.release)
            if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(stamps):
                raise ValueError("Video and timestamps disagree")
            warnings.append("Legacy capture. Replayed camera estimates and optional local map metadata.")
        for i, t, nav in timeline(drive, load=partial(load_plan, lanes=True)):
            if i in changes:
                tracker = PaintTracker()
            revision = revisions[i]
            match = nav.status(t) == "matched" and not nav.wide_match
            if logged:
                row = read_log(stream, stamps[i], revision)
                live = row["match"]
                match = match and live["status"] == "matched" and not live["wide"]
                ctx, estimate, paint, lens = (row[k] for k in ("map_lanes","lane_estimate","paint","lens"))
            elif perception:
                if not video.grab():
                    raise ValueError(f"Missing frame {i}")
                if i % 4 == 0:
                    ok, image = video.retrieve()
                    if not ok:
                        raise ValueError(f"Unreadable frame {i}")
                    ctx = lane_context(nav, t)
                    tracker.update(i, image, nav.ahead(t), nav.speed, ctx, t)
                    estimate, paint, lens = tracker.estimate, tracker.measurement, None
            else:
                ctx, estimate, paint, lens = {}, None, None, None
            current = nav.route if match else None
            if active is not None and (current is not active or i in changes):
                boundaries.append(i)
            active = current
            if i % STRIDE:
                continue
            k = i // STRIDE
            out["seconds"][k], out["revision"][k] = t, revision
            out["motion"][k], out["motion_valid"][k] = nav.window(t, with_valid=True)
            out["speed"][k] = nav.speed
            if lens:
                out["intrinsics_px"][k] = lens["intrinsics_px"]
                out["lens_valid"][k] = True
            if paint:
                out["paint_xy"][k] = [paint["left"], paint["right"]]
                out["paint_valid"][k] = True
            contexts.append(ctx)
            out["lane_estimate"][k] = estimate["index"] if estimate else 0
            out["lane_count"][k] = ctx.get("count", 0)
            if "kind" in ctx:
                out["decision"][k] = (ctx["kind"]+" "+ctx["modifier"]).strip()
                out["approach_count"][k] = ctx["approach_count"] or 0
                out["distance_m"][k] = ctx["distance_m"]
                out["vertex"][k] = ctx["vertex"]
            path = nav.ahead(t) if match else None
            if path is not None:
                paths[k] = path
                out["nodes"][k], out["arms"][k], _ = graph(nav.route, nav.progress, nav.heading, path)
                out["matched"][k] = True
            label = truth.ahead(i, HORIZON + 1) if truth else None
            if label is not None:
                valid = DISTANCES <= label[0][-1]
                out["driven_xy"][k, valid] = sample(label)[valid]
                out["driven_valid"][k] = valid
        if logged and next(stream, None) is not None:
            raise ValueError("Extra observations after the last frame")

    for name in ("valid", "active"):
        lanes = zeros(max(1, int(out["approach_count"].max())), dtype=bool)
        for k, ctx in enumerate(contexts):
            for idx in ctx.get(name, []):
                lanes[k, idx-1] = True
        out["map_"+name] = lanes
    valid = out["driven_valid"] & (out["nodes"][:, :, 7] > 0)
    automatic = valid & trusted_distances(truth, frames, boundaries) if truth else valid
    labels = CAPTURES / "labels" / drive_id(drive)
    review = reviewed_exclusions(labels / "events.jsonl", drive_id(drive), revisions, frames, truth)
    out["review_excluded"] = automatic & review
    out["route_target_valid"] = automatic & ~review
    if label_track is not None:
        if truth is None or not np.array_equal(label_track.time, truth.time):
            raise ValueError("The alternate label track must use the same frame clock")
        # Recheck the cutoff under the new arc length as well as the original one.
        kept = trusted_distances(label_track, frames, boundaries)
        removed = reviewed_exclusions(
            labels / "events.jsonl", drive_id(drive), revisions, frames, label_track
        )
        out["label_route_valid"] = out["route_target_valid"] & kept & ~removed
    # Avoid bridging camera dropouts, plan changes and temporary lost matches.
    gaps = np.diff([int(row["uptime_ns"]) for row in stamps]) > 150_000_000
    continuous = np.diff(np.r_[0, gaps.cumsum()][frames]) == 0
    out["previous_valid"] = np.r_[False, continuous & (np.diff(out["seconds"]) < 0.6)]
    segments = np.searchsorted(boundaries, frames, side="right")
    out["route_previous_valid"] = out["previous_valid"] & out["matched"] & np.r_[
        False, out["matched"][:-1] & (np.diff(segments) == 0) & (np.diff(out["revision"]) == 0)
    ]
    report = dict(drive=drive.name, frames=len(stamps), stride=STRIDE, samples=n,
                  gaps_over_150ms=int(gaps.sum()), route_boundaries=len(boundaries),
                  excluded_route_points=int((valid & ~out["route_target_valid"]).sum()),
                  review_excluded_points=int(out["review_excluded"].sum()),
                  route_target_points=int(out["route_target_valid"].sum()),
                  warnings=warnings)
    if perception:
        out["reviewed_lanes"] = reviewed_lanes(labels / "lanes.csv", frames, len(stamps))
        out["reviewed_valid"] = out["reviewed_lanes"][:, 0] > 0
    return out, paths, report


def samples(drive, vision):
    out, _, report = build_samples(drive, perception=True)
    n = report["samples"]
    if any(len(v) != n for v in vision.values()):
        raise ValueError("Vision cache and timestamps disagree")
    out["vehicle_id"] = tracklets(vision["boxes"], out["previous_valid"])
    for key in ("matched","paint_valid","lane_estimate","lens_valid","reviewed_valid",
                "map_valid","route_target_valid","driven_valid","vehicle_id"):
        report[key] = int(out[key].reshape(n, -1).any(axis=1).sum())
    return out, report


def prepare(drive):
    cached = cache(drive)
    with np.load(cached) as data:
        vision = dict(data)
    out, report = samples(drive, vision)
    folder = cached.parent
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "samples.npz"
        np.savez_compressed(path, **out, **vision)
        path.replace(folder / path.name)
    (folder / "coverage.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    print(f"Saved {folder / 'samples.npz'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", nargs="?", help="defaults to the latest recording")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    drives = replay_drives(args.drive)
    if not drives:
        parser.error("No recordings with motion data")
    prepare(drives[0])


if __name__ == "__main__":
    main()
