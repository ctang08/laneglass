"""Render an offline, hindsight ribbon from an iPhone drive. Never live guidance."""

import argparse
import json
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from drive_paths import PREDICTIONS, drive_id, replay_drives
from lane_alignment import align_projection, estimate_lanes
from replay_masks import road_masks
from trajectory import Trajectory


def lens_parameters(camera, image_shape, intrinsics_px=None):
    """Focal lengths and principal point in the decoded landscape image."""
    h, w = image_shape[:2]
    if intrinsics_px is None:
        f = w / (2 * np.tan(np.radians(camera.horizontal_fov_deg) / 2))
        return np.array([f, f, w / 2, h / 2])
    k = np.asarray(intrinsics_px, dtype=float)
    if not (
        k.shape == (4,)
        and np.isfinite(k).all()
        and (k[:2] > 0).all()
        and 0 <= k[2] < w
        and 0 <= k[3] < h
    ):
        raise ValueError("Invalid intrinsics for the decoded image")
    return k


@dataclass
class Camera:
    # Estimates for the landscape windshield mount. Positive yaw points the lens left.
    height_m: float = 1.35
    horizontal_fov_deg: float = 72.0
    yaw_left_deg: float = 5.0
    pitch_up_deg: float = 1.5
    roll_deg: float = 0.0

    def __post_init__(self):
        if not (
            0.3 < self.height_m < 4
            and 15 < self.horizontal_fov_deg < 160
            and all(abs(a) < 45 for a in (self.yaw_left_deg, self.pitch_up_deg, self.roll_deg))
        ):
            raise ValueError("Invalid mount geometry")

    def at(self, track, index):
        if track.tilt is None:
            return self
        pitch, roll = track.tilt
        return replace(
            self,
            pitch_up_deg=self.pitch_up_deg + pitch[index],
            roll_deg=self.roll_deg + roll[index],
        )

    def project(self, shape, right, forward, intrinsics_px=None):
        """Pinhole projection of points on the local road plane."""
        fx, fy, cx, cy = lens_parameters(self, shape, intrinsics_px)
        pitch, yaw, roll = np.radians([self.pitch_up_deg, self.yaw_left_deg, self.roll_deg])
        x = np.cos(yaw) * right + np.sin(yaw) * forward
        z = np.cos(yaw) * forward - np.sin(yaw) * right
        y = self.height_m * np.cos(pitch) + z * np.sin(pitch)
        depth = z * np.cos(pitch) - self.height_m * np.sin(pitch)
        scale = fx / np.maximum(depth, 0.1)
        u = cx + scale * (x * np.cos(roll) - y * np.sin(roll))
        v = cy + (fy / fx) * scale * (x * np.sin(roll) + y * np.cos(roll))
        return np.column_stack((u, v)), depth, scale


def pixels(points):
    return np.rint(points * 16).astype(np.int32)


def draw(frame, camera, ahead, travelled, mask, alignment=None, *, intrinsics_px=None):
    """Render an outlined blue band with distance-anchored direction markers."""
    if ahead is None:
        return False
    s, right, forward = ahead
    h, w = frame.shape[:2]
    xy, z, scale = camera.project(frame.shape, right, forward, intrinsics_px)
    align_projection(xy, s, frame.shape, alignment)
    visible = np.flatnonzero(
        (z > 1) & (xy[:, 1] < 1.15 * h) & (xy[:, 0] > -0.08 * w) & (xy[:, 0] < 1.08 * w)
    )
    if len(visible) < 4:
        return False
    # Stop as the path leaves the camera. Never connect across an offscreen bend.
    run = np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1)[0]
    if len(run) < 4 or s[run[0]] > 10:
        return False
    xy, scale, s = xy[run], scale[run], s[run]
    tangent = np.gradient(xy, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 0.001)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    # ~0.85 m band, narrow on receding turns with a minimum visible width.
    # Blend the thickness floor continuously through a side-on turn.
    projected = 0.43 * scale * np.hypot(0.16, tangent[:, 1])
    radius = np.hypot(w / 245, projected)
    edges = normal * radius[:, None]
    strip = np.vstack((xy + edges, (xy - edges)[::-1]))
    x, y, width, height = cv2.boundingRect(strip.astype(np.float32))
    x0, x1 = max(0, x - 5), min(w, x + width + 5)
    y0, y1 = max(0, y - 5), min(h, y + height + 5)
    if x1 <= x0 or y1 <= y0:
        return False
    roi = frame[y0:y1, x0:x1]
    outline = pixels(strip - [x0, y0])
    overlay = roi.copy()
    cv2.fillPoly(overlay, [outline], (251, 104, 6), cv2.LINE_AA, shift=4)
    cv2.polylines(overlay, [outline], True, (189, 64, 4), 5, cv2.LINE_AA, shift=4)
    cv2.polylines(overlay, [outline], True, (255, 226, 132), 2, cv2.LINE_AA, shift=4)
    # A chevron moves smoothly towards the camera as the car passes each marker.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    for distance in np.arange((5 - travelled) % 6, s[-1], 6):
        if distance <= s[0]:
            continue
        size = 0.56 * np.interp(distance, s, radius)
        along = np.interp(distance, s, arc)
        if min(along, arc[-1] - along) < size * 0.45:
            continue
        center = np.array([np.interp(distance, s, a) for a in xy.T]) - [x0, y0]
        d = np.array([np.interp(distance, s, a) for a in tangent.T])
        across = np.array([-d[1], d[0]])
        points = center + size * np.array([across - 0.35 * d, 0.38 * d, -across - 0.35 * d])
        cv2.polylines(
            overlay,
            [pixels(points)],
            False,
            (255, 255, 255),
            max(2, round(size * 0.26)),
            cv2.LINE_AA,
            shift=4,
        )
    if mask is None:
        cv2.addWeighted(overlay, 0.83, roi, 0.17, 0, dst=roi)
    else:
        # Clip to the predicted road surface, softening the segmentation boundary.
        alpha = cv2.resize(mask, (w, h))[y0:y1, x0:x1]
        alpha = np.clip((alpha.astype(np.float32) - 70) / 185, 0, 1) * 0.85
        if alpha.max() == 0:
            return False
        roi[:] = cv2.blendLinear(overlay, roi, alpha, 1 - alpha)
    return True


@contextmanager
def encoder(output, fps, size):
    """Encode to a temporary file, publishing the result only on success."""
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp) / "replay.mp4"
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            yield process.stdin
        if process.returncode:
            raise RuntimeError("FFmpeg encoding failed")
        target.replace(output)


def export(reader, output, track, camera, masks, lanes, start, stop, fps, size):
    if start:
        reader.set(cv2.CAP_PROP_POS_FRAMES, start)
    with encoder(output, fps, size) as stream:
        for i in range(start, stop):
            ok, image = reader.read()
            if not ok:
                raise ValueError(f"Video ended at frame {i} of {stop}")
            draw(
                image,
                camera.at(track, i),
                track.ahead(i),
                track.distance[i],
                masks.at(i) if masks else None,
                lanes[i - start] if lanes is not None else None,
            )
            stream.write(memoryview(image))
            if (i - start) % 1000 == 0:
                print(f"Rendering {i-start+1}/{stop-start}", flush=True)


def replay(drive, args):
    video = drive / "video.mp4"
    track = Trajectory.load(drive)
    folder = PREDICTIONS / drive_id(drive)
    folder.mkdir(parents=True, exist_ok=True)
    geometry = {"pitch_up_deg": track.pitch_up_deg}
    if args.mount:
        geometry.update(json.loads(args.mount.read_text()))
    camera = Camera(**geometry)
    reader = cv2.VideoCapture(str(video))
    try:
        size = (
            int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or fps <= 0:
            raise ValueError(f"Could not open {video}")
        if size[0] < size[1]:
            raise ValueError("This mount estimate requires landscape footage")
        count = len(track.time)
        if int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise ValueError("MP4 frame count differs from timestamps.csv")
        start = int(np.searchsorted(track.time, args.start))
        stop = int(np.searchsorted(track.time, args.end)) if args.end is not None else count
        if start >= stop:
            raise ValueError("Empty time range")
        masks = None if args.no_mask else road_masks(video, count, folder, args.stride, start, stop)
        lanes = estimate_lanes(video, track, start, stop) if masks else None
        name = "replay" if masks else "replay_unmasked"
        if start or stop < count:
            name += f"_{args.start:g}-{format(args.end, 'g') if args.end is not None else 'end'}s"
        output = folder / (name + ".mp4")
        print(
            f"{drive.name} | {camera} | speed lag {track.speed_delay_s:.2f}s | offline replay",
            flush=True,
        )
        export(reader, output, track, camera, masks, lanes, start, stop, fps, size)
        print(f"Saved {output}", flush=True)
    finally:
        reader.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "drive", nargs="?", help="drive directory or name under captures/drives (default latest)"
    )
    parser.add_argument("--all", action="store_true", help="render all iPhone drives")
    parser.add_argument("--start", type=float, default=0.0, help="first sensor time in seconds")
    parser.add_argument("--end", type=float, help="end time in seconds, exclusive")
    parser.add_argument("--mount", type=Path, help="JSON camera geometry override")
    parser.add_argument(
        "--stride", type=int, default=9, help="frames between YOLOP masks (1 for every frame)"
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="show raw projection without lane alignment or road masking",
    )
    args = parser.parse_args()
    if args.stride < 1 or args.start < 0 or (args.drive and args.all):
        parser.error("Use a positive stride, nonnegative start and either a drive or --all.")
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg to encode H.264 video.")
    drives = replay_drives(args.drive, all_drives=args.all)
    if not drives:
        parser.error("No iPhone captures found.")
    cv2.setNumThreads(1)
    for drive in drives:
        replay(drive, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        raise SystemExit(f"Replay failed: {error}") from error
