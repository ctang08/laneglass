"""Compare cached IPM views with the active map plan and offline driven path."""

import argparse
import json
from html import escape
from pathlib import Path

import cv2
import numpy as np

from drive_paths import PREDICTIONS, drive_id, replay_drives
from planned_route import Navigator, PlannedRoute
from replay_planned import frames, recorded_routes
from trajectory import Trajectory

from .ipm import GroundGrid

PLAN = (247, 133, 28)  # BGR
DRIVEN = (39, 170, 255)


def plans_for(drive):
    """An explicit clear in routes.csv takes priority over every fallback."""
    if (drive / "routes.csv").exists():
        plans = recorded_routes(drive, lambda root, name: PlannedRoute.load(root / name))
        return plans, "Recorded plan"
    if (drive / "route.json").exists():
        return {0: PlannedRoute.load(drive / "route.json")}, "Recorded plan"
    legacy = PREDICTIONS / drive_id(drive) / "planned_route.geojson"
    if legacy.exists():
        return {0: PlannedRoute.load(legacy)}, "Retrospective plan"
    return {}, "No plan"


def overlay(bev, ground, path, color):
    """Draw only inside camera coverage. Keep the original alpha and grid scale."""
    if path is None:
        return bev.copy()
    distance, right, forward = path
    xy = ground.pixels(right, forward)
    pts = np.rint(xy * 16).astype(np.int32)
    ppm = ground.pixels_per_m
    result = bev[:, :, :3].copy()
    # Draw the entire polyline before masking to avoid joining separated visible runs.
    for width, ink in [(0.68, (45, 32, 20)), (0.48, color)]:
        cv2.polylines(result, [pts], False, ink, max(1, round(width * ppm)), cv2.LINE_AA, 4)
    for j in np.searchsorted(distance, np.arange(6, distance[-1], 7)):
        tangent = xy[j] - xy[j - 1]
        tangent /= max(np.linalg.norm(tangent), 1e-6)
        normal = np.array([-tangent[1], tangent[0]])
        tail = xy[j] - 0.15 * ppm * tangent
        wing = 0.18 * ppm * normal
        chevron = np.array([tail - wing, xy[j] + 0.15 * ppm * tangent, tail + wing])
        cv2.polylines(
            result,
            [np.rint(chevron * 16).astype(np.int32)],
            False,
            (255, 255, 255),
            max(1, round(ppm * 0.1)),
            cv2.LINE_AA,
            4,
        )
    out = bev.copy()
    visible = bev[:, :, 3] > 0
    out[visible, :3] = result[visible]
    return out


def triptych(views, ground, source, caption, bev_title="Original BEV"):
    """Use the same scale, crop and pixel origin for all three panels."""
    h, w = views[0].shape[:2]
    scale = min(500 / h, 520 / w)
    w, h = round(w * scale), round(h * scale)
    cell = max(340, w)
    panel = np.full((h + 114, 78 + 3 * cell + 32, 3), (30, 24, 19), np.uint8)
    ink, muted = (249, 245, 239), (201, 189, 174)

    def text(s, x, y, color, size=0.52):
        cv2.putText(panel, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    y = 63
    left = 60 + (cell - w) // 2
    for i, (view, title, color) in enumerate(
        zip(views, [bev_title, source, "Driven estimate"], [ink, PLAN, DRIVEN])
    ):
        x = left + i * (cell + 16)
        cv2.rectangle(panel, (x, 26), (x + 19, 32), color, -1)
        text(title, x + 32, 37, ink, 0.74)
        tile = cv2.resize(view, (w, h), interpolation=cv2.INTER_AREA)
        panel[y : y + h, x : x + w] = np.where(tile[:, :, 3:] > 0, tile[:, :, :3], (48, 41, 34))
    step = max(5, 5 * int(np.ceil(ground.forward_m / 70)))
    for m in range(0, ground.forward_m + 1, step):
        v = y + round((h - 1) * (1 - m / ground.forward_m))
        text(f"{m:2d} m", left - 53, v + 5, muted, 0.46)
        cv2.line(panel, (left - 8, v), (left - 2, v), muted)
    text(caption, 60, y + h + 32, muted)
    text("(c) OpenStreetMap contributors", panel.shape[1] - 289, y + h + 32, muted)
    return panel


def compare(drive, folder, output):
    samples = {}
    for file in sorted(folder.glob("frame_*.json")):
        meta = json.loads(file.read_text())
        i = meta["frame"]
        if file.stem != f"frame_{i:06d}" or drive_id(Path(meta["drive"])) != folder.name:
            raise ValueError(f"Wrong drive or frame for {file}")
        samples[i] = (file.with_suffix(".png"), meta)
    if not samples:
        return
    plans, source = plans_for(drive)
    if not any(plans.values()):
        for file, _ in samples.values():
            yield file, None, source, "no route"
        return
    nav = Navigator()
    try:
        trace = Trajectory.load(drive)
    except (OSError, ValueError) as exc:
        print(f"{drive.name}: no driven estimate ({exc})")
        trace = None
    for i, t in frames(drive, nav):
        if i in plans:
            nav.set_route(plans[i])
        if i not in samples:
            continue
        file, meta = samples.pop(i)
        if abs(t - meta["seconds"]) > 1e-4:
            raise ValueError(f"Timestamp mismatch for {file}")
        ground = GroundGrid(**meta["grid"])
        horizon = max(45, 2 * ground.forward_m + ground.width_m)
        plan = nav.ahead(t, horizon)
        status = nav.status(t)
        if plan is None:
            yield file, None, source, status if status != "matched" else "no usable path"
        else:
            bev = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
            ppm = ground.pixels_per_m
            if bev is None or bev.shape != (ground.forward_m * ppm, ground.width_m * ppm, 4):
                raise ValueError(f"Missing or inconsistent RGBA image at {file}")
            driven = trace.ahead(i, horizon) if trace else None
            planned = overlay(bev, ground, plan, PLAN)
            actual = overlay(bev, ground, driven, DRIVEN)
            caption = f"{drive.name}    /    Frame {i}    /    {t:.1f} s"
            if driven is None:
                caption += "    /    No driven estimate"
            filtered = meta.get("tilt_source", "").startswith("kalman_")
            panel = triptych(
                [bev, planned, actual],
                ground,
                source,
                caption,
                "Kalman BEV" if filtered else "Original BEV",
            )
            dest = output / folder.name
            dest.mkdir(parents=True, exist_ok=True)
            sheet = dest / (file.stem + "_compare.jpg")
            if not cv2.imwrite(str(dest / file.name), planned) or not cv2.imwrite(
                str(sheet), panel
            ):
                raise OSError(f"Could not write comparison for {file}")
            yield file, sheet, source, status
        if not samples:
            return
    raise ValueError(f"Missing recorded frames for {drive.name}: {list(samples)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", nargs="?", help="defaults to all drives with IPM exports")
    parser.add_argument("--kalman", action="store_true", help="use filtered preview exports")
    args = parser.parse_args()
    root = PREDICTIONS / ("ipm_kalman" if args.kalman else "ipm")
    output = PREDICTIONS / (root.name + "_routes")
    drives = replay_drives(args.drive, all_drives=True)
    groups, skipped = {}, []
    for drive in drives:
        folder = root / drive_id(drive)
        for file, sheet, source, status in compare(drive, folder, output):
            if sheet is None:
                skipped.append(f"{drive.name} / {file.stem} / {status}")
                continue
            url = sheet.relative_to(output).as_posix()
            planned = sheet.with_name(file.name).relative_to(output).as_posix()
            pair = file.with_name(file.stem + "_pair.jpg").relative_to(root).as_posix()
            groups.setdefault(source, []).append(
                f'<figure><img width="1310" loading="lazy" src="{escape(url)}" '
                f'alt="{escape(source)} and driven estimate for {file.stem}">'
                f'<figcaption><a href="{escape(planned)}">Plan PNG</a> '
                f'<a href="{escape(url)}">Full comparison</a> '
                f'<a href="../{root.name}/{escape(pair)}">Front camera and BEV</a></figcaption></figure>'
            )
    if not (groups or skipped):
        parser.error("No IPM samples found. Run python -m nn.preview_ipm first.")
    output.mkdir(parents=True, exist_ok=True)
    index = output / ("index.html" if not args.drive else drive_id(drives[0]) + ".html")
    index.write_text(gallery(groups, skipped, args.kalman))
    print(f"{sum(map(len, groups.values()))} comparisons, {len(skipped)} skipped. {index}")


def gallery(groups, skipped, kalman=False):
    title = "Planned and driven paths" + (" · Offline Kalman IPM" if kalman else "")
    links, sections = [], []
    for name, cards in sorted(groups.items()):
        key = name.split()[0].lower()
        title = f"{name}s ({len(cards)})"
        links.append(f'<a href="#{key}">{title}</a>')
        sections.append(f'<h2 id="{key}">{title}</h2>' + "\n".join(cards))
    if skipped:
        sections.append(
            "<h2>Frames without guidance</h2><ul>"
            + "".join(f"<li>{escape(s)}</li>" for s in skipped)
            + "</ul>"
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} • Carthing</title>
<style>
body{{max-width:1310px;margin:36px auto;background:#0c1117;color:#e6edf4;
font:16px/1.5 system-ui,sans-serif;padding:0 3%}}h1{{letter-spacing:-.04em;margin:0}}
p{{max-width:860px;color:#c1cdd8}}img{{display:block;width:100%;height:auto}}
figure{{margin:26px 0;background:#13181e;border-radius:12px;overflow:hidden}}
nav,figcaption{{display:flex;gap:10px 24px;flex-wrap:wrap}}
figcaption{{padding:4px 5% 18px}}
a{{color:#8bdaee;text-underline-offset:4px}}a:hover{{color:white}}
</style><h1>{title}</h1>
<p>Blue follows the map from the estimated car position.
Orange reconstructs the drive using later GPS and motion. Each row uses one camera frame
and one ground scale. The shaded area falls outside the camera view.</p>
<p>Recorded plans were active during capture. Retrospective plans were made afterward.
Both projections depend on approximate calibration and a flat road.</p>
<nav>{' '.join(links)}</nav>
{''.join(sections)}
<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a></html>"""


if __name__ == "__main__":
    main()
