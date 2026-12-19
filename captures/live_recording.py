"""Record one live USB session without coupling capture to window refreshes."""

import csv
import json
import time
from collections import Counter, deque
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from queue import Full, Queue

from record_drive import DRIVES, create_drive, sensor_writer, video_writer


@contextmanager
def recording(render, latest, output=DRIVES):
    # Bound the backlog of compressed frames and sensor lines. If encoding
    # cannot keep up, finalize both files instead of silently dropping frames.
    events = Queue(maxsize=160)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(_save, events, render, latest, output)

        def submit(now, event):
            if worker.done():
                worker.result()
            if event:
                try:
                    events.put_nowait((now, event))
                except Full:
                    raise RuntimeError("Recorder fell behind. Closing this drive.") from None

        try:
            yield submit
        finally:
            while not worker.done():
                try:
                    events.put(None, timeout=0.1)
                    break
                except Full:
                    continue
            worker.result()


def _save(events, render, latest, output):
    preroll = deque(maxlen=256)
    folder = None
    sensors = start = None
    last_plan = None
    frame_count = route_count = 0
    coverage = Counter()
    with ExitStack() as files:
        while (item := events.get()) is not None:
            now, event = item
            if isinstance(event, bytes):
                if sensors is None:
                    preroll.append(item)
                else:
                    sensors(event, now - start)
                continue

            raw = event.frame.decode()
            if raw.shape[0] > raw.shape[1]:
                if folder is not None:
                    raise RuntimeError(
                        "Phone rotated during recording. Remount in landscape and restart."
                    )
                latest.append(render(event, raw, "WAITING FOR LANDSCAPE"))
                continue
            if folder is None:
                # Capture even while waiting for GPS, a destination or a reliable course.
                folder = create_drive(output)
                print(f"Recording to {folder.resolve()}", flush=True)
                start = preroll[0][0] if preroll else now
                epoch = time.time_ns() - (time.monotonic_ns() - start)
                sensors = files.enter_context(sensor_writer(folder, epoch))
                video = files.enter_context(video_writer(folder, start, epoch, 30, phone=True))
                history = files.enter_context(
                    (folder / "routes.csv").open("w", newline="", buffering=1)
                )
                changes = csv.writer(history)
                changes.writerow(["frame", "uptime_ns", "revision", "route_file"])
                evidence = files.enter_context(
                    (folder / "observations.jsonl").open("w", buffering=1)
                )
                setup = dict(
                    schema=1, width=raw.shape[1], height=raw.shape[0],
                    mount=asdict(render.camera),
                    mount_source="user" if render.custom_mount else "default",
                    auto_calibration=render.calibration is not None,
                    paint_enabled=not render.geometry_only,
                    neural_preview=render.predictor is not None,
                )
                (folder / "camera.json").write_text(json.dumps(setup, indent=2) + "\n")
                for stamp, line in preroll:
                    sensors(line, stamp - start)
                preroll.clear()

            # A selection invalidates the old route immediately. The new
            # geometry may arrive several frames later, or routing may fail.
            key = (event.revision, event.route is not None)
            if key != last_plan:
                name = ""
                if event.route is not None:
                    route_count += 1
                    name = "route.json" if route_count == 1 else f"route_{route_count}.json"
                    (folder / name).write_text(json.dumps(event.route, ensure_ascii=False) + "\n")
                changes.writerow([frame_count, event.frame.uptime_ns, event.revision, name])
                last_plan = key
            rendered = render(event, raw.copy(), "REC")
            row = dict(
                frame=frame_count, sequence=event.frame.sequence, uptime_ns=event.frame.uptime_ns,
                revision=event.revision, match=event.match, speed_m_s=float(event.speed),
                map_lanes=event.lanes or {}, lens=event.lens, **rendered.observation,
            )
            line = json.dumps(row, allow_nan=False, separators=(",", ":"))
            video(raw, now, event.frame[1:], rendered.image)
            evidence.write(line + "\n")
            coverage["matched"] += int((event.match or {}).get("status") == "matched")
            coverage["mapped lane choices"] += int(bool(row["map_lanes"].get("valid")))
            coverage["lane estimates"] += int(row["lane_estimate"] is not None)
            coverage["camera intrinsics"] += int(row["lens"] is not None)
            latest.append(rendered)
            frame_count += 1
    if folder is None:
        print("No landscape frames received. No recording saved.", flush=True)
    else:
        print("Frame coverage " + ", ".join(f"{key} {n}/{frame_count}" for key, n in coverage.items()))
        print(f"Drive saved to {folder.resolve()}", flush=True)
