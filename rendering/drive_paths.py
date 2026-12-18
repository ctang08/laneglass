"""Local recording and output paths shared by rendering and RibbonNet."""

import csv
from pathlib import Path

CAPTURES = Path(__file__).resolve().parents[1] / "captures"
DRIVES = CAPTURES / "drives"
PREDICTIONS = CAPTURES / "predictions"
UNTRAINED_GROUPS = ("unseen_data", "not_trained")


def _legacy_ids():
    """Keep old checkpoint identifiers and prediction directories stable after relabeling."""
    path = DRIVES / "drive_ids.csv"
    if not path.is_file():
        return {}
    with path.open(newline="") as stream:
        return {row["folder"]: row["original_id"] for row in csv.DictReader(stream)}


def drive_id(drive):
    return _legacy_ids().get(drive.name, drive.name)


def _by_time(path):
    # New labels and legacy compact timestamps must sort together across groups.
    return path.name.replace("-", "")


def drive_folders():
    roots = [DRIVES, DRIVES / "trained", *(DRIVES / group for group in UNTRAINED_GROUPS)]
    return sorted(
        (
            path
            for root in roots
            if not root.is_symlink()
            for path in root.glob("drive_*")
            if path.is_dir() and not path.is_symlink()
        ),
        key=_by_time,
    )


def resolve_drive(name):
    """Accept a folder name, a previous recording ID, or an explicit directory."""
    path = Path(name)
    if path.is_dir():
        return path
    if path.parent != Path(".") and (DRIVES / path).is_dir():
        return DRIVES / path
    ids = _legacy_ids()
    matches = [d for d in drive_folders() if path.name in (d.name, ids.get(d.name))]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous drive name {name}. Pass an explicit directory.")
    if not matches:
        raise FileNotFoundError(f"No recording found for {name}")
    return matches[0]


def replay_drives(name=None, *, all_drives=False):
    """Resolve one explicit path or select the latest or all phone recordings."""
    if name:
        return [resolve_drive(name)]

    drives = [d for d in drive_folders() if (d / "imu.csv").is_file()]
    return drives if all_drives else drives[-1:]


def mark_trained(drives):
    """Promote only local training inputs after a successful checkpoint save."""
    for drive in drives:
        if (
            drive.parent.name not in UNTRAINED_GROUPS
            or drive.is_symlink()
            or drive.parent.is_symlink()
            or drive.parent.parent.resolve() != DRIVES.resolve()
        ):
            continue
        target = DRIVES / "trained" / drive.name
        if not drive.name.startswith("drive_") or target.parent.is_symlink():
            raise ValueError(f"Unexpected drive location: {drive}")
        target.parent.mkdir(exist_ok=True)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        drive.rename(target)
