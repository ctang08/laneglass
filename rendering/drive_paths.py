"""Local recording and output paths shared by rendering and RibbonNet."""

from pathlib import Path

CAPTURES = Path(__file__).resolve().parents[1] / "captures"
DRIVES = CAPTURES / "drives"
PREDICTIONS = CAPTURES / "predictions"


def replay_drives(name=None, *, all_drives=False):
    """Resolve one explicit path or select the latest or all phone recordings."""
    if name:
        path = Path(name)
        return [path if path.is_dir() else DRIVES / path]

    drives = sorted(d for d in DRIVES.glob("drive_*") if (d / "imu.csv").is_file())
    return drives if all_drives else drives[-1:]
