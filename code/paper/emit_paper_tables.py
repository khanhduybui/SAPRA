"""Emit the LaTeX rows for the paper's result tables from physics_control artifacts.

Keeping the tables machine-generated removes the transcription and rounding drift
that crept in when they were maintained by hand.

    py code/paper/emit_paper_tables.py            # all four tables
    py code/paper/emit_paper_tables.py tn_all     # one table
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from _common import ROOT
HS = (24, 48, 72, 168, 336)
BB = ("iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS")
SITES = {
    "tn": (ROOT / "checkpoints/trungnam/SAPRA", 1000.0, 1),
    "dk": (ROOT / "checkpoints/dkasc/SAPRA_DKASC", 1.0, 2),
}


def rows(site):
    base, scale, _ = SITES[site]
    out = {}
    for H in HS:
        for r in json.load(open(base / f"physics_control_h{H}.json"))["rows"]:
            m = r["metrics"]
            out[(H, r["backbone"])] = dict(
                raw=m["mae_base"] / scale, phys=m["mae_base_phys"] / scale,
                sapra=m["mae"] / scale, d=r["gain_vs_physics"],
                pd_=r["peak_gain_vs_physics"], r2=m["r2"],
            )
    return out


def pct(v):
    return rf"$-${abs(v):.1f}\%" if v < 0 else rf"+{v:.1f}\%"


def full_table(site):
    _, _, dec = SITES[site]
    d = rows(site)
    for H in HS:
        print(rf"        \multirow{{6}}{{*}}{{{H}h}}")
        for i, b in enumerate(BB):
            r = d[(H, b)]
            lead = "" if i == 0 else "                     "
            print(f"{lead}         & {b:<12} & {r['raw']:.{dec}f} & {r['phys']:.{dec}f} "
                  f"& {r['sapra']:.{dec}f} & {pct(r['d'])} & {pct(r['pd_'])} & {r['r2']:.3f} \\\\")
        print(r"        \midrule")


def summary_table(site):
    _, _, dec = SITES[site]
    d = rows(site)
    for H in HS:
        g = [d[(H, b)] for b in BB]
        print(f"        {H}h & {st.mean(x['raw'] for x in g):.{dec}f} "
              f"& {st.mean(x['phys'] for x in g):.{dec}f} "
              f"& {st.mean(x['sapra'] for x in g):.{dec}f} "
              f"& {pct(st.mean(x['d'] for x in g))} "
              f"& {pct(st.mean(x['pd_'] for x in g))} "
              f"& {st.mean(x['r2'] for x in g):.3f} \\\\")


TABLES = {
    "tn_all": lambda: full_table("tn"), "dkasc_all": lambda: full_table("dk"),
    "tn_summary": lambda: summary_table("tn"), "dkasc_summary": lambda: summary_table("dk"),
}

if __name__ == "__main__":
    want = sys.argv[1:] or list(TABLES)
    for name in want:
        print(f"% ===== {name} =====")
        TABLES[name]()
        print()
