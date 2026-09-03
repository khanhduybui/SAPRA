"""Unified data pipeline entrypoint.

Examples:
    python code/prepare_data.py raw
    python code/prepare_data.py merge
    python code/prepare_data.py validate
    python code/prepare_data.py all
    python code/prepare_data.py download-nwp --start 2025-01-01 --end 2026-02-28
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
LEGACY_DIR = CODE_DIR / "legacy"


TASKS = {
    "raw": LEGACY_DIR / "build_main_dataset.py",
    "download-nwp": LEGACY_DIR / "download_nwp.py",
    "merge": LEGACY_DIR / "build_merged_dataset.py",
    "validate": LEGACY_DIR / "validate_data.py",
}


def run_script(path: Path, extra_args: list[str] | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing pipeline script: {path}")
    old_argv = sys.argv[:]
    sys.path.insert(0, str(CODE_DIR.parent))  # code/ has the shared schema module
    try:
        sys.argv = [str(path)] + list(extra_args or [])
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old_argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate SAPRA datasets.")
    parser.add_argument("task", choices=[*TASKS, "all"])
    args, extra = parser.parse_known_args()

    if args.task == "all":
        for task in ("raw", "merge", "validate"):
            print(f"\n=== prepare_data: {task} ===")
            run_script(TASKS[task])
        return

    run_script(TASKS[args.task], extra)


if __name__ == "__main__":
    main()
