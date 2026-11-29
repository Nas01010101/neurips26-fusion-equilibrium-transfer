"""Corresponding discharge snapshots for the 3D view and its poloidal cross-sections."""
import json
from pathlib import Path

import numpy as np

FIG = Path(__file__).resolve().parents[1] / "docs/figures"


def discharges():
    source = json.loads((FIG / "diiid_replay.json").read_text())["frames"]
    target = json.loads((FIG / "shot_replay.json").read_text())["frames"]
    if len(source) != 2 * len(target) - 1:
        raise ValueError("Re-export the DIII-D sequence for this MAST replay")
    return source, target


def mast_slice(frames, index):
    """Original frame at even indices, interpolated arc-length samples at half-steps."""
    k, half_step = divmod(index, 2)
    if not half_step:
        return frames[k]
    return {key: (np.asarray(frames[k][key]) + frames[k+1][key]) / 2 for key in ("axis", "c")}
