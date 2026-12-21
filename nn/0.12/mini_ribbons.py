"""Export the simulator's driven centerline in each Bench2Drive Mini front image."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nn.shared.road_graph import DISTANCES
from mini import SHAPE, TOWNS, labels, plan, prepare, project, read_image, records, reference
from replay_navigation import encoder
from ribbon012 import HEIGHT, WIDTH

PREVIEW = (960, 600)


def centerline(trace, distance, i, camera):
    """Draw consecutive 3D path segments, clipping at 75 m and the camera near plane."""
    mask = np.zeros(tuple(SHAPE), np.uint8)
    start = distance[i]
    end = min(start + DISTANCES[-1], distance[-1])
    if end <= start:
        return mask
    # Keep all bends, the exact endpoint and all in-range training stations.
    ahead = start + DISTANCES
    s = np.unique(np.r_[distance[i : np.searchsorted(distance, end)], ahead[ahead < end], end])
    xyz = np.column_stack([np.interp(s, distance, a) for a in trace.T])
    camera_from_world = np.asarray(camera["world2cam"])
    depth = xyz @ camera_from_world[0, :3] + camera_from_world[0, 3]
    # Clip individual segments so an excursion behind the camera never draws a chord.
    a, b = xyz[:-1].copy(), xyz[1:].copy()
    da, db = depth[:-1], depth[1:]
    crossing = (da > 1) != (db > 1)
    if crossing.any():
        alpha = (1 - da[crossing]) / (db[crossing] - da[crossing])
        hit = a[crossing] + alpha[:, None] * (b[crossing] - a[crossing])
        a[crossing & (da <= 1)] = hit[da[crossing] <= 1]
        b[crossing & (db <= 1)] = hit[db[crossing] <= 1]
    use = (da > 1) | (db > 1)
    if use.any():
        points = np.stack((a[use], b[use]), axis=1).reshape(-1, 3)
        uv, _ = project(points, camera_from_world, camera)
        # OpenCV clips each segment at the image border. Never join across a missing span.
        segments = np.floor(uv).astype(np.int32).reshape(-1, 2, 2)
        cv2.polylines(mask, list(segments), False, 255, 1, cv2.LINE_8)
    return mask


def frame_labels(trace, distance, i, camera, path, semantic):
    # The full and visible lines have no map or estimated-pose dependency.
    line = centerline(trace, distance, i, camera)
    visible = line.copy()
    visible[(semantic != 1) & (semantic != 24)] = 0
    # Reuse the trainer's simulator targets before pose-variant availability filtering.
    uv, bins, keep, eligible, on_route = labels(trace, distance, i, camera, path, semantic)
    query = distance[i] + DISTANCES
    enough = query <= distance[-1]
    # Preserve positions even when hidden by traffic or far from the navigation plan.
    depth = trace @ np.asarray(camera["world2cam"])[0, :3] + camera["world2cam"][0][3]
    in_frame = enough & (np.interp(query, distance, depth) > 1)
    in_frame &= (uv >= 0).all(1) & (uv < SHAPE[::-1]).all(1)
    return (
        line,
        visible,
        dict(
            future_valid=enough,
            in_frame=in_frame,
            uv=np.where(in_frame[:, None], uv, np.nan),
            route_eligible=eligible & on_route,
            target_valid=keep,
            target=np.where(keep[:, None], bins, -1).astype(np.int16),
        ),
    )


def preview(bgr, line, visible, uv, split, town, frame):
    """Use thicker strokes for display only. The mask files stay one pixel wide."""
    out = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)
    ink, teal, orange, white = (29, 24, 20), (175, 245, 44), (46, 175, 255), (245, 247, 249)
    for mask, width, color in ((line, 13, ink), (line, 7, orange), (visible, 7, teal)):
        stroke = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
        out[cv2.resize(stroke, (960, 540), interpolation=cv2.INTER_NEAREST) > 0] = color
    for x, y in uv[np.isfinite(uv).all(1)]:
        p = int(x * 960 / SHAPE[1]), int(y * 540 / SHAPE[0])
        cv2.circle(out, p, 5, ink, -1, cv2.LINE_AA)
        cv2.circle(out, p, 3, white, -1, cv2.LINE_AA)
    out = cv2.copyMakeBorder(out, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=ink)

    def text(x, s, color=white):
        cv2.putText(out, s, (x, 577), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)

    text(18, f"{town}  /  {frame:05}  /  {split.upper()}")
    for x, color, title in ((342, teal, "Visible path"), (523, orange, "Masked path")):
        cv2.line(out, (x, 571), (x + 26, 571), color, 4, cv2.LINE_AA)
        text(x + 38, title)
    cv2.circle(out, (740, 571), 4, white, -1, cv2.LINE_AA)
    text(755, "Ribbon targets")
    return out


def write_image(file, image):
    if not cv2.imwrite(str(file), image):
        raise IOError(f"Could not write {file}")


def export_town(root, split, town, clip, stream, index):
    data = records(clip)
    poses, trace, distance = reference(data)
    route = plan(data)
    folder = root / split / town
    for name in ("line", "visible"):
        (folder / name).mkdir(parents=True)
    rows = []
    for i, row in enumerate(data):
        _, path = route.local(poses[i])
        line, visible, stations = frame_labels(
            trace,
            distance,
            i,
            row["sensors"]["CAM_FRONT"],
            path,
            read_image(clip, i, semantic=True),
        )
        rows.append(stations)
        filename = f"{i:05}.png"
        write_image(folder / "line" / filename, line)
        write_image(folder / "visible" / filename, visible)
        points = stations["uv"][stations["target_valid"]]
        panel = preview(read_image(clip, i), line, visible, points, split, town, i)
        if i == len(data) // 4:
            write_image(root / "previews" / f"{town}.jpg", panel)
        stream.write(panel.tobytes())
        rel = folder.relative_to(root)
        index.writerow(
            (
                split,
                town,
                i,
                f"{clip.name}/camera/rgb_front/{i:05}.jpg",
                rel / "line" / filename,
                rel / "visible" / filename,
                rel / "stations.npz",
            )
        )
    arrays = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    np.savez_compressed(
        folder / "stations.npz",
        frame=np.arange(len(rows)),
        stations_m=DISTANCES,
        shape=SHAPE,
        grid_shape=[HEIGHT, WIDTH],
        **arrays,
    )
    return dict(split=split, town=town, frames=len(data), clip=clip.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bench2drive_mini"))
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clips = prepare(args.root)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "previews").mkdir()
    manifest = dict(
        source="Bench2Drive Mini simulator poses",
        version="Ribbon 0.12",
        image_root=str(args.root),
        horizon_m=int(DISTANCES[-1]),
        recordings=[],
    )
    with (root / "index.csv").open("x", newline="") as file:
        index = csv.writer(file)
        index.writerow(("split", "town", "frame", "rgb", "line", "visible", "stations"))
        for split, towns in TOWNS.items():
            with encoder(root / "previews" / f"{split}.mp4", 10, PREVIEW) as stream:
                for town in towns:
                    entry = export_town(root, split, town, clips[town], stream, index)
                    manifest["recordings"].append(entry)
                    print(split, town, entry["frames"], flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
