# Fraction of private MAST frames where the closure lacks a feature and keeps alpha = 1 (every 15th shot).
# Run from the repo root: PYTHONPATH=src:vendor/starter:vendor/starter/fusion_scoring uv run python scripts/closure_coverage.py
# Paths point at the 2026-10-24 Final build (iter4_cache is the 4-pass base solve the closure reads).
import glob
import os
import pickle

import numpy as np

from fusion_eq.closure import mast_features

R = os.path.join(os.environ.get("FUSION_RUNS_DIR", "runs"), "final")
model = pickle.load(open("weights/closure-d3d-gbm.pkl", "rb"))
rows = sorted(glob.glob(f"{R}/rows_private/*.pkl"))[::15]
n = miss = 0
for p in rows:
    row = pickle.load(open(p, "rb"))
    base = np.load(f"{R}/iter4_cache/shot_{p.split('/')[-1][:4]}.npz")
    X = mast_features(row, base["psirz"])
    ok = np.isfinite(X).all(1)
    n += len(ok); miss += int((~ok).sum())
print(f"shots {len(rows)} frames {n} alpha=1 frames {miss} ({100*miss/n:.1f}%)")
