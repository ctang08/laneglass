"""List or clear camera captures. Run after stopping the frame collector."""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--drive", metavar="NAME", help="remove one drive folder by name")
    choice.add_argument("--all", action="store_true", help="empty the captures folder")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent / "captures"
    if root.is_symlink():
        parser.exit(1, "The captures folder is a symbolic link. Aborting.\n")
    if not root.exists():
        print(f"No captures folder at {root}.")
        return

    if args.drive is not None:
        name = args.drive
        if Path(name).name != name or not name.startswith("drive_"):
            parser.error("Pass a drive folder name, without a path.")
        drive = root / name
        if drive.is_symlink() or not drive.is_dir():
            parser.error(f"No drive folder named {name} in {root}.")
        targets = [drive]
    else:
        targets = sorted(root.iterdir())

    if not targets:
        print(f"{root} is empty.")
        return

    for path in targets:
        print(path)
    if not (args.all or args.drive):
        print("Use --drive NAME for one drive or --all for everything listed.")
        return

    try:
        confirmation = input("Permanently remove the listed items and their contents? Type DELETE: ")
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
