"""Regenerate the paper's artifacts, cheapest stage first.

    py code/paper/make_all.py figures     # ~2 min, no training
    py code/paper/make_all.py analyses    # hours, re-runs the ablations
    py code/paper/make_all.py all

The stages are ordered by cost and by dependency. ``figures`` reads existing
result artifacts and rewrites the PNGs, so it is safe to run at any time.
``analyses`` recomputes those artifacts and is only needed after the adapters
change. ``verify`` re-derives every number in report.tex from the artifacts and
exits non-zero on a mismatch; run it before building the PDF.

Not included: training the backbones and adapters (code/trungnam/train.py,
code/dkasc/train_dkasc.py) and the physics-control sweep, which take many hours
and are driven by tools/rebuild_results.ps1.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
ROOT = PAPER_DIR.parent.parent

# (label, script, args) -- each entry writes artifacts the paper cites.
FIGURES = [
    ("fig 3-5  gain/scatter/forecast", "make_paper_figs.py", []),
    ("fig 2    lead-time curve", "leadtime_curve.py", []),
    ("fig 6-8  diurnal/case/DM", "final_analysis.py", []),
]

ANALYSES = [
    ("tab:ablation  component knock-outs", "ablation_components.py", []),
    ("tab:simple    NWP-integration baselines", "ablation_baselines.py", []),
] + [
    (f"tab:nwplag    {site} H={H}", script, ["--backbone", "LSTM", "--horizon", str(H)])
    for site, script in (("TN", "ablation_nwp_lag_tn.py"), ("DKASC", "ablation_nwp_lag_dk.py"))
    for H in (48, 168)
]

STAGES = {"figures": FIGURES, "analyses": ANALYSES}


def run(label: str, script: str, args: list[str]) -> bool:
    print(f"\n=== {label}  ({script})", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(PAPER_DIR / script), *args], cwd=ROOT)
    ok = r.returncode == 0
    print(f"    {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "verify", "all"])
    args = ap.parse_args()

    stages = ["figures", "analyses"] if args.stage == "all" else [args.stage]
    failed = []
    for stage in stages:
        if stage == "verify":
            continue
        for label, script, extra in STAGES[stage]:
            if not run(label, script, extra):
                failed.append(label)

    if failed:
        print(f"\n{len(failed)} step(s) failed:")
        for f in failed:
            print("  -", f)
        return 1

    # Verification is the last word: tables and figures are only correct if the
    # paper still agrees with the artifacts they were built from.
    print("\n=== verify report.tex against the artifacts", flush=True)
    return subprocess.run([sys.executable, str(PAPER_DIR / "verify_paper.py")],
                          cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
