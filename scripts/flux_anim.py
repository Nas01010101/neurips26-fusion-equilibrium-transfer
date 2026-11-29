"""flux_surfaces.mp4: Figure 3 of the project page as an animation. The three DIII-D bench shots of
flux_surfaces.png run through every bench frame (every 10th EFIT time) instead of frame 4. Black is
EFIT, blue the physics solve alone, orange Final 1. Twin slopes are cross-fitted by bench half, but the Finals were chosen on these shots, so the selection is in-sample.

Run: .venv/bin/python scripts/flux_anim.py [--runs DIR] [--data DIR]
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from figstyle import BLUE, INK, MUTED, ORANGE, psi_norm, use
from figures import D3D_COLS, OUT, d3d_frame, norm_from_edge
from matplotlib.animation import FFMpegWriter, FuncAnimation

SHOTS = ["d3d_shot_0003ff34e7", "d3d_shot_5201c7c69e", "d3d_shot_a007acef88"]
LEVELS, WIDTHS, DASH = [0.25, 0.5, 0.75, 1.0], [0.9, 0.9, 0.9, 2.0], (0, (4, 2.5))
VARIANTS = [("sym", "physics solve alone", BLUE), ("clo4_mpv", "Final 1 pipeline", ORANGE)]


def load(runs, data, shot):
    t = pq.read_table(data / "data" / "diii_d_train" / f"{shot}.parquet", columns=D3D_COLS).to_pydict()
    bench = {v: np.load(runs / "benchC" / v / f"{shot}.npz") for v, _, _ in VARIANTS}
    return t, bench


def draw_shot(ax, shot, t, bench, i):
    k = int(bench["sym"]["frames"][i])
    R, Z, gt, edge, axis = d3d_frame(t, k)
    pa, pe = norm_from_edge(gt, R, Z, edge, axis)
    # Same 8 cm clip box as flux_surfaces.png, so separatrix legs do not clutter the view.
    RR, ZZ = np.meshgrid(R, Z)
    lo, hi = edge.min(0) - 0.08, edge.max(0) + 0.08
    near = (RR > lo[0]) & (RR < hi[0]) & (ZZ > lo[1]) & (ZZ < hi[1])
    clip = lambda a: np.where(near, a, np.nan)
    ax.contour(R, Z, clip(psi_norm(gt, pa, pe)), levels=LEVELS[:-1], colors=INK, linewidths=0.9)
    ax.plot(edge[:, 0], edge[:, 1], color=INK, lw=2.0)
    for v, _, c in VARIANTS:
        p = bench[v]["psirz"][i].astype(float)
        p = p - np.nanmean(p) + np.nanmean(gt)  # bench psi carries an additive offset
        ax.contour(R, Z, clip(psi_norm(p, pa, pe)), levels=LEVELS, colors=c, linewidths=WIDTHS,
                   linestyles=[DASH])
    ax.plot(*axis, "o", color=INK, ms=3.5)
    ax.set_aspect("equal")
    ax.set_xlim(0.95, 2.45)
    ax.set_ylim(-1.3, 1.3)
    ax.set_title(f"shot {shot[-10:]}, t = {t['efit_times'][0][k]:.0f} ms", fontsize=9.5,
                 fontweight=400, color=MUTED)
    ax.set_xlabel("R (m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("FUSION_RUNS_DIR", "runs")))
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("FUSION_DATA_DIR", "data")))
    ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    use()
    plt.rcParams["savefig.bbox"] = None  # animation frames need a fixed size
    shots = [(s, *load(a.runs, a.data, s)) for s in SHOTS]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.24, wspace=0.08)
    handles = [plt.Line2D([], [], color=INK, lw=2, label="EFIT (training label)")] + [
        plt.Line2D([], [], color=c, lw=2, ls=DASH, label=lab) for _, lab, c in VARIANTS]

    def draw(step):
        for ax, (shot, t, bench) in zip(axes, shots):
            ax.clear()
            # Shots have 9 to 30 bench frames; each runs start to end over the same steps.
            n = len(bench["sym"]["frames"])
            draw_shot(ax, shot, t, bench, round(step * (n - 1) / (a.steps - 1)))
        axes[0].set_ylabel("Z (m)")
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        return ()

    FuncAnimation(fig, draw, frames=a.steps).save(OUT / "flux_surfaces.mp4", dpi=150, writer=FFMpegWriter(
        fps=4, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "26"]))
    plt.close(fig)
    print("flux_surfaces.mp4", f"{(OUT / 'flux_surfaces.mp4').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
