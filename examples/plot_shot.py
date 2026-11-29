"""Plot one predicted MAST shot from a solved cache.

Each cache file holds, per EFIT frame: psirz (n, 65, 65) on R in [0.06, 2.0] m and Z in [-2, 2] m,
q95 (n,), betaN (n,) and the vertical shift z_shift (n,) in metres.
scripts/infer.sh writes these under $RUNS/infer/; T<N>V/ holds the submitted MAST flux of Final N.

Run: .venv/bin/python examples/plot_shot.py RUNS/infer/T1V/shot_0000.npz [--frame 20] [--out shot.png]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, Z = np.linspace(0.06, 2.0, 65), np.linspace(-2.0, 2.0, 65)

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--frame", type=int, default=None, help="EFIT frame index; default is the middle one")
ap.add_argument("--out", default="shot.png")
a = ap.parse_args()

p = np.load(a.npz)
psi, q95, bn = p["psirz"], p["q95"], p["betaN"]
k = len(psi) // 2 if a.frame is None else a.frame
print(f"{len(psi)} frames; frame {k}: q95={q95[k]:.2f} betaN={bn[k]:.2f} z_shift={p['z_shift'][k]:+.3f} m")

fig, (ax, axt) = plt.subplots(1, 2, figsize=(9, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
ax.contour(R, Z, psi[k], levels=20, colors="#eb6834", linewidths=0.9, negative_linestyles="solid")
ax.set(aspect="equal", xlabel="R (m)", ylabel="Z (m)", title=f"psi, frame {k}")
axt.plot(q95, label="q95")
axt.plot(bn, label="betaN")
axt.axvline(k, color="0.6", lw=1)
axt.set(xlabel="EFIT frame")
axt.legend(frameon=False)
fig.tight_layout()
fig.savefig(a.out, dpi=120)
print("wrote", a.out)
