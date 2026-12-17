"""Cache a small sample of synchronized KITTI raw camera and GPS/IMU records.

Source and non-commercial license: https://www.cvlibs.net/datasets/kitti/raw_data.php
Only requested ZIP members are downloaded. Each image keeps its original frame ID.
"""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np

from drive_paths import PREDICTIONS

CACHE = PREDICTIONS / "kitti"
BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


def fetch(url, span):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"Range": "bytes=" + span}), timeout=30) as r:
                if r.status != 206:
                    raise ValueError("Expected a partial response from KITTI")
                start = int(r.headers["Content-Range"].split()[1].split("-")[0])
                return start, r.read()
        except OSError:
            if attempt == 2:
                raise


def cache_drive(drive, spacing, poses_only=False):
    from yolop import create_session, predict_masks

    name = "2011_09_26_drive_" + drive
    url = f"{BASE}/{name}/{name}_sync.zip"
    folder = CACHE / drive
    folder.mkdir(parents=True, exist_ok=True)
    # zipfile validates member CRCs. Leave unrequested sections as sparse holes.
    with tempfile.TemporaryFile() as f:
        start, data = fetch(url, "-2097152")
        f.seek(start)
        f.write(data)
        archive = ZipFile(f)
        infos = sorted(archive.infolist(), key=lambda m: m.header_offset)
        end = {a.filename: b.header_offset for a, b in zip(infos, infos[1:])}
        end[infos[-1].filename] = archive.start_dir
        poses = [m for m in infos if "/oxts/data/" in m.filename and m.file_size]
        images = {
            int(Path(m.filename).stem): m
            for m in infos
            if "/image_02/data/" in m.filename and m.file_size
        }
        path = folder / "oxts.txt"
        if not path.exists():
            a, b = poses[0].header_offset, end[poses[-1].filename]
            if b - a > 8_000_000:
                raise ValueError("Expected contiguous GPS/IMU records")
            start, data = fetch(url, f"{a}-{b-1}")
            f.seek(start)
            f.write(data)
            records = sorted(poses, key=lambda m: m.filename)
            path.write_bytes(
                b"".join(
                    Path(m.filename).stem.encode() + b" " + archive.read(m).strip() + b"\n"
                    for m in records
                )
            )
        ids, xy, yaw = read_poses(path)
        distance = arc_length(xy)
        print(f"{drive}: {len(ids)} poses, {distance[-1]:.0f} m", flush=True)
        if poses_only:
            return

        # Avoid overweighting stationary frames. Reserve 50 m for the future path.
        indices = np.searchsorted(distance, np.arange(0, distance[-1] - 50, spacing))
        todo = [
            int(ids[i])
            for i in indices
            if ids[i] in images
            and distance[-1] - distance[i] >= 50
            and not (folder / f"{ids[i]}.npz").exists()
        ]
        session = create_session(threads=4)

        def get_image(i):
            member = images[i]
            return fetch(url, f"{member.header_offset}-{end[member.filename]-1}")

        with ThreadPoolExecutor(max_workers=5) as pool:
            for i, (start, data) in zip(todo, pool.map(get_image, todo)):
                f.seek(start)
                f.write(data)
                frame = cv2.imdecode(
                    np.frombuffer(archive.read(images[i]), np.uint8), cv2.IMREAD_COLOR
                )
                masks = predict_masks(session, frame)
                np.savez_compressed(
                    folder / f"{i}.npz",
                    masks=np.stack(masks),
                    preview=cv2.imencode(".jpg", frame)[1],
                )
        print(f"{drive}: cached {len(todo)} new frames", flush=True)


def read_poses(path):
    # KITTI's local scaled Mercator approximation. Yaw is positive toward north.
    ids, lat, lon, yaw = np.loadtxt(path, usecols=(0, 1, 2, 6), unpack=True)
    scale = 6378137 * np.cos(np.deg2rad(lat[0]))
    xy = scale * np.column_stack((np.deg2rad(lon), np.arcsinh(np.tan(np.deg2rad(lat)))))
    return ids.astype(int), xy - xy[0], yaw


def arc_length(xy):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drives", nargs="+", help="2011-09-26 drive IDs, e.g. 0005 0009")
    parser.add_argument(
        "--spacing", type=float, default=5, help="approximate meters between frames"
    )
    parser.add_argument("--poses-only", action="store_true")
    args = parser.parse_args()
    for drive in args.drives:
        if not drive.isdigit() or len(drive) != 4 or args.spacing <= 0:
            parser.error("Use four-digit drive IDs and positive spacing")
        cache_drive(drive, args.spacing, args.poses_only)
