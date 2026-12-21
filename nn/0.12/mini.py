"""Read the Mini release and build fixed reference labels for offline scoring."""

import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from nn.shared.road_graph import DISTANCES, sample
from ribbon012 import HEIGHT, WIDTH
from pose import Camera, Reading, Route

MANIFEST = "https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/docs/bench2drive_mini_10.json"
MANIFEST_SHA = "710cf3efa982172976e892ef702d33d550456039d5d4e82fdddbb56dc0fc2c6f"
ARCHIVES = "https://huggingface.co/datasets/rethinklab/Bench2Drive/resolve/main"
TOWNS = {
    "train": ("Town01", "Town03", "Town11", "Town12", "Town13", "Town15"),
    "validation": ("Town04", "Town10HD"),
    "test": ("Town02", "Town05"),
}
SHAPE = np.array([900, 1600])
OFFSETS = (0.0, -0.5, 0.5)  # added antenna offset in metres to vehicle right


def fetch(path, url, digest, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Use --download to fetch Mini.")
        with TemporaryDirectory(dir=path.parent) as tmp:
            partial = Path(tmp) / path.name
            subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", str(partial), url], check=True)
            fetch(partial, url, digest, False)
            partial.rename(path)
        return
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path}")


def prepare(root, download=False):
    """Check the pinned release and unpack only three same-index data streams."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "mini.json"
    fetch(manifest, MANIFEST, MANIFEST_SHA, download)
    clips = {}
    for name, spec in json.loads(manifest.read_text()).items():
        archive = root / name
        clip = root / name.removesuffix(".tar.gz")
        town = name.split("_")[1]
        clips[town] = clip
        fetch(archive, f"{ARCHIVES}/{name}", spec["sha256"], download)
        if clip.exists():
            continue
        with TemporaryDirectory(dir=root) as tmp, tarfile.open(archive, "r|gz") as source:
            for member in source:
                path = Path(member.name)
                if not member.isfile() or path.parts[:1] != (clip.name,):
                    continue
                rel = path.relative_to(clip.name)
                if re.fullmatch(
                    r"(anno/\d{5}\.json\.gz|camera/(rgb_front/\d{5}\.jpg|semantic_front/\d{5}\.png))",
                    str(rel),
                ):
                    target = Path(tmp) / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as out:
                        shutil.copyfileobj(source.extractfile(member), out)
            (Path(tmp) / clip.name).rename(clip)
    towns = sum(TOWNS.values(), ())
    if sorted(towns) != sorted(clips):
        raise ValueError("Expected one Mini clip per town with disjoint splits")
    return clips


def records(clip, *, sensors_only=False):
    names = sorted((clip / "anno").glob("*.json.gz"))
    frames = [f"{i:05}" for i in range(len(names))]
    if not frames or [f.name.split(".")[0] for f in names] != frames:
        raise ValueError(f"Non-contiguous annotations in {clip}")
    streams = [("rgb_front", "jpg")]
    if not sensors_only:
        streams.append(("semantic_front", "png"))
    for folder, ext in streams:
        paths = (clip / "camera" / folder).glob(f"*.{ext}")
        if sorted(f.stem for f in paths) != frames:
            raise ValueError(f"Missing or unmatched {folder} in {clip}")
    result = []
    for path in names:
        with gzip.open(path) as f:
            record = json.load(f)
        if sensors_only:
            # Keep privileged poses, world transforms and labels out of reconstruction.
            cam = record["sensors"]["CAM_FRONT"]
            fields = ("intrinsic", "cam2ego", "image_size_x", "image_size_y")
            sensors = {
                k: record[k]
                for k in (
                    "x",
                    "y",
                    "theta",
                    "speed",
                    "angular_velocity",
                    "x_command_near",
                    "y_command_near",
                )
            }
            sensors["sensors"] = {"CAM_FRONT": {k: cam[k] for k in fields}}
            result.append(sensors)
            continue
        ego, cam = record["bounding_boxes"][0], record["sensors"]["CAM_FRONT"]
        if ego["class"] != "ego_vehicle" or not np.allclose(
            np.array(cam["cam2ego"]) @ cam["world2cam"], ego["world2ego"], rtol=0, atol=0.003
        ):
            raise ValueError(f"Pose mismatch in {path}")
        result.append(record)
    return result


def arc(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def route_xy(waypoints):
    """Assemble one offline route using only the logged navigation waypoints."""
    points = np.asarray(waypoints, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.05]
    points = points[keep]
    if len(points) < 2 or not np.isfinite(points).all() or np.diff(arc(points)).max() > 8:
        raise ValueError("Insufficient or discontinuous Mini route")
    # The first near waypoint is already a few metres ahead at frame zero.
    first = points[1] - points[0]
    return np.vstack((points[0] - 8 * first / np.linalg.norm(first), points))


def project(points, transform, camera):
    """CARLA forward/right/up to pinhole right/down/forward."""
    matrix = np.asarray(transform)
    x, y, z = (points @ matrix[:3, :3].T + matrix[:3, 3]).T
    uvw = np.stack((y, -z, x), axis=1) @ np.asarray(camera["intrinsic"]).T
    uv = uvw[:, :2] / np.maximum(x[:, None], 1.0)
    inside = (x > 1) & (uv >= 0).all(1) & (uv < SHAPE[::-1]).all(1)
    return uv, inside


def labels(trace, distance, frame, camera, plan, semantic):
    """Supervise with the future expert trajectory only where it follows the route."""
    query = distance[frame] + DISTANCES
    future = np.column_stack([np.interp(query, distance, axis) for axis in trace.T])
    uv, inside = project(future, camera["world2cam"], camera)
    # Keep the eligibility rule fixed for every perturbed version of the map.
    eligible = (query <= distance[-1]) & inside & (DISTANCES <= plan[0][-1])
    right, forward = sample(plan).T
    ego_from_world = np.asarray(camera["cam2ego"]) @ camera["world2cam"]
    xyz = future @ ego_from_world[:3, :3].T + ego_from_world[:3, 3]
    on_route = np.linalg.norm(xyz[:, :2] - np.column_stack((forward, right)), axis=1) <= 1.5
    x, y = np.floor(np.clip(uv, 0, SHAPE[::-1] - 1)).astype(int).T
    road = np.isin(semantic[y, x], (1, 24))  # CARLA road and road line
    valid = eligible & on_route & road
    bins = np.zeros_like(uv, dtype=np.int64)
    bins[valid] = np.floor(uv[valid] * [WIDTH, HEIGHT] / SHAPE[::-1]).astype(np.int64)
    return uv, bins, valid, eligible, on_route


def read_image(clip, frame, semantic=False):
    stream = "semantic_front" if semantic else "rgb_front"
    ext = "png" if semantic else "jpg"
    path = clip / "camera" / stream / f"{frame:05}.{ext}"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    expected = tuple(SHAPE) if semantic else (*SHAPE, 3)
    if image is None or image.shape != expected or image.dtype != np.uint8:
        raise ValueError(f"Unexpected Mini image at {path}")
    return image


def calibration(cam):
    return Camera(
        np.array(cam["intrinsic"]),
        np.array(cam["cam2ego"]),
        cam["image_size_x"],
        cam["image_size_y"],
    )


def observation(record, index, offset):
    # CARLA compass is clockwise from north. Its world +x points east and +y south.
    yaw = record["theta"] - np.pi / 2
    return Reading(
        index * 0.1,
        record["x"] - offset * np.sin(yaw),
        record["y"] + offset * np.cos(yaw),
        yaw,
        record["speed"],
        record["angular_velocity"][2],
        antenna_forward=-1.4,
    )


def plan(records):
    return Route(route_xy([[r["x_command_near"], r["y_command_near"]] for r in records]))


def reference(records):
    """Only the evaluator and supervised targets can read ground-truth poses."""
    ego = [r["bounding_boxes"][0] for r in records]
    trace = np.asarray([e["location"] for e in ego])
    yaw = np.deg2rad([e["rotation"][2] for e in ego])
    poses = np.column_stack((trace[:, :2], yaw))
    distance = arc(trace)
    if not np.isfinite(poses).all() or np.diff(distance).max() > 3:
        raise ValueError("Discontinuous expert poses")
    return poses, trace, distance
