"""Shared plumbing for the scripts that produce the paper's tables and figures.

Importing this module puts the shared core (``code/``) and the DKASC pipeline
(``code/dkasc/``) on ``sys.path``, so every script in this package can say
``from schema import ...`` regardless of how it is invoked. It also holds the
pieces that were previously copy-pasted between the analysis scripts: the
figure style, the Trung Nam feature-frame loader, and the checkpoint loaders
that reconstruct a frozen backbone and its trained adapter.

Import it before anything from the shared core:

    from _common import ROOT, IMG_DIR, apply_style
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------- paths -----
PAPER_DIR = Path(__file__).resolve().parent
CODE_DIR = PAPER_DIR.parent
ROOT = CODE_DIR.parent
IMG_DIR = ROOT / "report" / "images"
RESULT_DIR = ROOT / "result"

for _p in (CODE_DIR, CODE_DIR / "dkasc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------- style -----
# One palette for every figure in the paper. C_BASE is the frozen backbone,
# C_SAPRA the adapter, C_PEAK the peak-region series.
C_BASE, C_SAPRA, C_PEAK = "#4C72B0", "#C44E52", "#55A868"


def apply_style():
    """Matplotlib defaults shared by all paper figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 200, "savefig.bbox": "tight",
    })
    return plt


# ----------------------------------------------------------------- data -----
def load_trungnam_series(merged_path, horizon, n_leads, layout="vars_first"):
    """Feature matrix, aligned timestamps and target indices for Trung Nam.

    Applies the same drop-auxiliary and drop-NaN steps as the training
    pipeline, so window indices here line up with the ones used at train time.
    ``layout`` selects whether the stored NWP block needs transposing from
    vars-first to lead-major.
    """
    import numpy as np
    import pandas as pd
    from schema import (drop_auxiliary_columns, target_indices,
                        vars_first_nwp_to_lead_major)

    df = pd.read_csv(merged_path, parse_dates=["timestamp"])
    ts_full = df["timestamp"]
    df = drop_auxiliary_columns(df)
    keep = df.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    ts = ts_full[keep].reset_index(drop=True)
    df = df[keep].reset_index(drop=True)

    vals = df.to_numpy(dtype=np.float32)
    if layout == "vars_first":
        vals = vars_first_nwp_to_lead_major(vals, horizon, n_leads)
    return vals, ts, target_indices(list(df.columns))


# ---------------------------------------------------------- checkpoints -----
def load_backbone(name, lookback, horizon, target_idx, ckpt_dir, device):
    """Rebuild a trained backbone and freeze it."""
    import torch
    from backbones import build_backbone
    from schema import SCADA_COLS
    from utils import freeze_module

    bb = build_backbone(name=name, lookback=lookback, horizon=horizon,
                        input_dim=SCADA_COLS, target_indices=target_idx)
    bb.load_state_dict(torch.load(
        ckpt_dir / f"{name}_Hybrid/{name}_Hybrid_{lookback}_{horizon}_backbone_best.pt",
        map_location=device, weights_only=True))
    bb.to(device).eval()
    freeze_module(bb)
    return bb


def load_adapter(name, lookback, horizon, target_dim, ckpt_dir, device,
                 peak_capacity=None):
    """Rebuild a trained SAPRA adapter.

    The hidden widths are read back from the checkpoint rather than assumed,
    so a checkpoint trained with different widths still loads. ``peak_capacity``
    is left at the SapraConfig default when None, which is what the scripts
    that do not rescale their inputs rely on.
    """
    import torch
    from adapter.spara import SapraAdapter, SapraConfig
    from schema import (HOUR_COS_INDEX, HOUR_SIN_INDEX, NWP_START,
                        NWP_VARS_PER_STEP)

    sd = torch.load(ckpt_dir / f"SAPRA/SAPRA_{name}_{lookback}_{horizon}_adapter_best.pt",
                    map_location=device, weights_only=True)
    extra = {} if peak_capacity is None else {"peak_capacity": peak_capacity}
    cfg = SapraConfig(
        horizon=horizon, target_dim=target_dim,
        input_dim=NWP_START + horizon * NWP_VARS_PER_STEP,
        nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP,
        nwp_lead_times=horizon,
        hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
        residual_scale=1.0, gate_bias_keep=0.3,
        daily_hidden=(sd["daily_encoder.0.weight"].shape[0]
                      if "daily_encoder.0.weight" in sd else 0),
        nano_hidden=sd["nano_net.0.weight"].shape[0],
        regime_hidden=sd["regime_net.0.weight"].shape[0],
        dropout=0.1, **extra)
    ad = SapraAdapter(cfg).to(device)
    ad.load_state_dict(sd)
    ad.eval()
    return ad
