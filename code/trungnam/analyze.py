"""Unified report-analysis entrypoint.

Examples:
    python code/analyze.py ablation
    python code/analyze.py stratified
    python code/analyze.py final
    python code/analyze.py all
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
LEGACY_DIR = CODE_DIR / "legacy"
PAPER_DIR = CODE_DIR.parent / "paper"

# The two tasks that feed the paper now live in code/paper/ alongside the rest
# of the artifact-producing code; stratified_analysis is not used by the paper
# and stays in legacy/.
TASKS = {
    "ablation": PAPER_DIR / "ablation_components.py",
    "stratified": LEGACY_DIR / "stratified_analysis.py",
    "final": PAPER_DIR / "final_analysis.py",
}


def run_script(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing analysis script: {path}")
    old_argv = sys.argv[:]
    sys.path.insert(0, str(CODE_DIR.parent))  # code/ has the shared schema module
    try:
        sys.argv = [str(path)]
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old_argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAPRA report analyses.")
    parser.add_argument("task", choices=[*TASKS, "all"])
    args = parser.parse_args()

    tasks = TASKS if args.task == "all" else {args.task: TASKS[args.task]}
    for name, path in tasks.items():
        print(f"\n=== analyze: {name} ===")
        run_script(path)


if __name__ == "__main__":
    main()
