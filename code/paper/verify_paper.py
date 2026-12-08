"""Cross-check every number in report.tex that is derived from a result artifact.

Run after regenerating results, before building the final PDF:

    python code/paper/verify_paper.py

Exits non-zero if any table row or headline claim disagrees with the artifacts,
so table drift cannot survive a rebuild unnoticed.
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from _common import ROOT
TEX = (ROOT / "report" / "report.tex").read_text(encoding="utf-8")
HS = (24, 48, 72, 168, 336)
BB = ("iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS")
SITES = {"tn": (ROOT / "checkpoints/site_vn/SAPRA", 1000.0, 1),
         "dk": (ROOT / "checkpoints/dkasc/SAPRA_DKASC", 1.0, 2)}

problems: list[str] = []


def check(cond, msg):
    if not cond:
        problems.append(msg)


def rows(site):
    base, scale, _ = SITES[site]
    out = {}
    for H in HS:
        doc = json.load(open(base / f"physics_control_h{H}.json"))
        check(doc["night_rule"] == "clock",
              f"{site} h{H}: night_rule={doc['night_rule']!r}, expected 'clock'")
        for r in doc["rows"]:
            m = r["metrics"]
            out[(H, r["backbone"])] = dict(
                raw=m["mae_base"] / scale, phys=m["mae_base_phys"] / scale,
                sapra=m["mae"] / scale, d=r["gain_vs_physics"],
                pd_=r["peak_gain_vs_physics"], r2=m["r2"], night=m["night_mae"])
    return out


TN, DK = rows("tn"), rows("dk")


def table_body(label):
    i = TEX.index("\\label{" + label + "}")
    mid = TEX.index("\\midrule", TEX.index("\\toprule", i))
    return TEX[mid:TEX.index("\\bottomrule", mid)]


def num(tok):
    tok = tok.replace("$-$", "-").replace("\\%", "").replace("$", "").replace("+", "")
    tok = tok.replace("\\textbf{", "").replace("}", "").replace("{,}", "")
    return float(tok.split("\\")[0].strip())


# ---- the two 30-row tables ---------------------------------------------------
for label, D, dec in (("tab:tn_all", TN, 1), ("tab:dkasc_all", DK, 2)):
    body, H = table_body(label), None
    seen = set()
    for line in body.splitlines():
        m = re.search(r"multirow\{6\}\{\*\}\{(\d+)h\}", line)
        if m:
            H = int(m.group(1))
        m = re.search(r"&\s*(" + "|".join(BB) + r")\s*&(.+?)\\\\", line)
        if not (m and H):
            continue
        b, cells = m.group(1), [c.strip() for c in m.group(2).split("&")]
        seen.add((H, b))
        exp = D[(H, b)]
        for got, want, tol, what in zip(
                map(num, cells),
                (exp["raw"], exp["phys"], exp["sapra"], exp["d"], exp["pd_"], exp["r2"]),
                (0.051, 0.051, 0.051, 0.051, 0.051, 0.0005) if dec == 1 else
                (0.0051, 0.0051, 0.0051, 0.051, 0.051, 0.0005),
                ("Raw", "+Phys", "SAPRA", "d_phys", "peak", "R2")):
            check(abs(got - want) <= tol, f"{label} {H}h/{b} {what}: tex={got} artifact={want:.4f}")
    check(seen == set(D), f"{label}: rows in tex {len(seen)} vs artifacts {len(D)}")

# ---- the two summary tables --------------------------------------------------
for label, D, dec in (("tab:tn_summary", TN, 1), ("tab:dkasc_summary", DK, 2)):
    lines = [l for l in table_body(label).splitlines() if "&" in l]
    check(len(lines) == 5, f"{label}: {len(lines)} rows, expected 5")
    for line, H in zip(lines, HS):
        cells = [c.strip() for c in line.split("&")]
        check(cells[0].strip().startswith(str(H)), f"{label}: row order at {H}h")
        g = [D[(H, b)] for b in BB]
        want = [st.mean(x[k] for x in g) for k in ("raw", "phys", "sapra", "d", "pd_", "r2")]
        for got, w, tol in zip(map(num, cells[1:7]), want,
                               (0.051, 0.051, 0.051, 0.051, 0.051, 0.0005) if dec == 1
                               else (0.0051, 0.0051, 0.0051, 0.051, 0.051, 0.0005)):
            check(abs(got - w) <= tol, f"{label} {H}h: tex={got} artifact={w:.4f}")

# ---- headline claims in the prose -------------------------------------------
for name, D, n_pos in (("Site VN", TN, 29), ("DKASC", DK, 28)):
    pos = sum(1 for v in D.values() if v["d"] > 0)
    check(pos == n_pos, f"{name}: {pos}/30 positive d_phys, paper says {n_pos}/30")
    check(all(v["pd_"] > 0 for v in D.values()), f"{name}: peak d_phys not positive in all 30")

h72 = [v["d"] for D in (TN, DK) for k, v in D.items() if k[0] >= 72]
check(len(h72) == 36 and all(x > 0 for x in h72), "H>=72: not all 36 configs positive")
check(f"{st.mean(TN[(336, b)]['d'] for b in BB):.1f}" == "23.8", "TN H336 mean d_phys != 23.8")
check(f"{st.mean(DK[(336, b)]['d'] for b in BB):.1f}" == "19.3", "DKASC H336 mean d_phys != 19.3")
pk = [v["pd_"] for v in DK.values()]
check(f"{min(pk):.1f}" == "31.8" and f"{max(pk):.1f}" == "79.3", "DKASC peak range != 31.8-79.3")

# ---- claims that must appear verbatim ---------------------------------------
for token in ("2{,}657", "2{,}493", "29/30", "28/30", "546{,}682", "23.8", "19.3"):
    check(token in TEX, f"expected token missing from report.tex: {token}")

# ---- no stale artefacts of earlier drafts -----------------------------------
for stale in ("2{,}900", "78{,}000", "1.5\\%$ at 24", "22.8\\%$ at 336"):
    check(stale not in TEX, f"stale text still present: {stale}")

# ---- Diebold-Mariano ---------------------------------------------------------
# The statistic, the per-step count and the BH count all live in one sentence,
# so a rerun that shifts any of them has to reach the paper too.
_dm = json.load(open(ROOT / "checkpoints/site_vn/SAPRA/final_analysis.json"))["dm_test"]
check(f"DM$={_dm['dm_mae']:.2f}$" in TEX,
      f"DM statistic does not match the artifact ({_dm['dm_mae']:.2f})")
_p = [r["p"] for r in _dm["by_horizon"]]
_n = len(_p)
_raw = sum(1 for p in _p if p < 0.05)
check(f"{_raw}/{_n} forecast steps" in TEX,
      f"per-step DM count does not match the artifact ({_raw}/{_n})")
_ps = sorted(_p)
_bh = max((i + 1 for i, p in enumerate(_ps) if p <= 0.05 * (i + 1) / _n), default=0)
check(f"$q=0.05$, {_bh} steps" in TEX,
      f"Benjamini-Hochberg count does not match the artifact ({_bh})")

# ---- commands mangled into control characters -------------------------------
# A backslash escape that survives editing as a raw control byte (\r -> CR from
# \ref, \t -> TAB from \text or \tau) leaves valid-but-wrong LaTeX: it compiles,
# renders as stray letters, and raises no undefined-reference warning.
for code, name in ((9, "TAB"), (11, "VT"), (12, "FF"), (7, "BEL"), (8, "BS"), (0, "NUL")):
    n = TEX.count(chr(code))
    check(n == 0, f"{n} stray {name} character(s): a LaTeX command was eaten by an escape")
for orphan in ("ef{fig:", "ef{tab:", "ef{eq:", "ef{sec:"):
    # "\ref{" reduced to "ef{" by a swallowed \r
    check(f"\\r{orphan}" in TEX or orphan not in TEX.replace("\\ref{", ""),
          f"orphaned reference fragment {orphan!r}: a backslash was lost")
check("\\%" in TEX and TEX.count("\\\\%") == 0, "percent signs look doubly escaped")

if problems:
    print(f"FAIL: {len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("OK: every table row and headline claim matches the artifacts")
