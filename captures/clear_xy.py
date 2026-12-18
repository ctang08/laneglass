"""List or clear captures or recorded drives. Stop the recorder before deleting."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendering"))
from drive_paths import drive_folders, drive_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drives",
        action="store_true",
        help="target recorded drive_* directories in the captures/drives/ folder",
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--drive", metavar="NAME", help="remove one drive folder by name")
    choice.add_argument(
        "--all", action="store_true", help="remove all listed items after confirmation"
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent / ("drives" if args.drives else "frames")
    if root.is_symlink():
        parser.exit(1, f"{root} is a symbolic link. Aborting.\n")
    if not root.exists():
        print(f"No folder at {root}.")
        return

    if args.drives:
        targets = drive_folders()
    else:
        targets = sorted(
            path for path in root.glob("drive_*") if not path.is_symlink() and path.is_dir()
        )

    if args.drive is not None:
        name = args.drive
        if Path(name).name != name or not name.startswith("drive_"):
            parser.error("Pass a drive folder name, without a path.")
        targets = [
            d for d in targets if name == d.name or (args.drives and name == drive_id(d))
        ]
        if len(targets) != 1:
            parser.error(f"Expected exactly one drive folder named {name} in {root}.")

    if not targets:
        print(f"No matching items in {root}.")
        return

    for path in targets:
        print(path)
    if not (args.all or args.drive):
        prefix = "--drives " if args.drives else ""
        print(f"Use {prefix}--drive NAME for one drive or {prefix}--all for everything listed.")
        return

    try:
        confirmation = input(
            "Permanently remove the listed items and their contents? Type DELETE: "
        )
    except (EOFError, KeyboardInterrupt):
        confirmation = ""
    if confirmation != "DELETE":
        print("Cancelled.")
        return

    for path in targets:
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)
    print("Cleared the listed items.")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"Cleanup stopped: {error}") from error
