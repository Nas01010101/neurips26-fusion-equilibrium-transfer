"""Animations for the project page and README.

mast_flux.mp4 / .gif / _poster.png: Final 1's zero-shot MAST flux through one private shot, drawn
  as psi_N inside the predicted plasma edge with MAST's coils, next to q95 and betaN over the shot.
diiid_bench.gif: EFIT against the bare solve and Final 1 through one DIII-D bench shot (in-sample:
  the bench fits the correction strengths), at the psi_N levels of flux_surfaces.png.
readme/plasma_shot.gif / .png: Final 1's zero-shot MAST psi_N contours and betaN in journal style.

Run: .venv/bin/python scripts/animations.py [--runs DIR] [--data DIR] [--only {all,hero}]
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from figstyle import BLUE, FAINT, GRID, INK, ORANGE, inside, psi_norm, use
from figures import (
    D3D_COLS,
    MAST_GEOM,
    OUT,
    R_MAST,
    Z_MAST,
    coil_polygons,
    d3d_frame,
    draw_machine,
    fill_plasma,
    geometry,
    mast_frame,
    norm_from_edge,
)
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon

DASH = (0, (4, 2.5))


def mast_animation(runs, shot="shot_0000", fps=10):
    p = np.load(runs / "final" / "clomv_cache" / f"{shot}.npz")
    psi, q95, bn = p["psirz"].astype(float), p["q95"], p["betaN"]
    frames = [mast_frame(f) for f in psi]
    g = geometry(MAST_GEOM)
    t = np.arange(len(psi))
    fig = plt.figure(figsize=(9, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.4, wspace=0.28,
                          left=0.08, right=0.97, top=0.93, bottom=0.1)
    ax = fig.add_subplot(gs[:, 0])
    axq, axb = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    marks = []
    for a, y, lab in ((axq, q95, "q95, edge safety factor"), (axb, bn, "βN, normalised pressure")):
        a.plot(t, y, color=FAINT, lw=2)
        line, = a.plot([], [], color=ORANGE, lw=2.2)
        dot, = a.plot([], [], "o", color=ORANGE, ms=7, mec="white", mew=1.6, zorder=5)
        a.set_title(lab, fontsize=10, fontweight=400)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_xlim(-1, len(t))
        marks.append((line, dot, y))
    axb.set_xlabel(f"time frame in private MAST shot {shot[-4:]}")

    def draw(k):
        ax.clear()
        edge, axis, psin = frames[k]
        draw_machine(ax, g)
        if edge is not None:
            fill_plasma(ax, R_MAST, Z_MAST, psin, edge)
            ax.plot(edge[:, 0], edge[:, 1], color=ORANGE, lw=2, zorder=4)
            ax.plot(*axis, "o", color="white", ms=5, mec=INK, mew=1, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(0, 2.0)
        ax.set_ylim(-2.1, 2.1)
        ax.set_xlabel("R (m)")
        ax.set_ylabel("Z (m)")
        ax.set_title(f"predicted flux, frame {k + 1}/{len(t)}")
        for line, dot, y in marks:
            line.set_data(t[: k + 1], y[: k + 1])
            dot.set_data([t[k]], [y[k]])
        return ()

    anim = FuncAnimation(fig, draw, frames=len(t))
    anim.save(OUT / "mast_flux.mp4", dpi=160, writer=FFMpegWriter(
        fps=fps, codec="libx264", bitrate=1800, extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]))
    anim.save(OUT / "mast_flux.gif", dpi=80, writer=PillowWriter(fps=fps))
    draw(int(np.argmax(bn)))  # poster: the frame of peak betaN
    fig.savefig(OUT / "mast_flux_poster.png", dpi=160)
    plt.close(fig)


def diiid_gif(runs, data, shot="d3d_shot_0003ff34e7", fps=3):
    t = pq.read_table(data / "data" / "diii_d_train" / f"{shot}.parquet", columns=D3D_COLS).to_pydict()
    sym, fin = (np.load(runs / "benchC" / v / f"{shot}.npz") for v in ("sym", "clo4_mpv"))
    frames = sym["frames"]
    levels, widths = [0.25, 0.5, 0.75, 1.0], [0.9, 0.9, 0.9, 2.0]
    fig, ax = plt.subplots(figsize=(4.2, 5.6))
    fig.subplots_adjust(bottom=0.26, top=0.93, left=0.16, right=0.97)
    handles = [plt.Line2D([], [], color=INK, lw=2, label="EFIT (training label)"),
               plt.Line2D([], [], color=BLUE, lw=2, ls=DASH, label="physics solve alone"),
               plt.Line2D([], [], color=ORANGE, lw=2, ls=DASH, label="Final 1 pipeline")]

    def draw(i):
        ax.clear()
        k = int(frames[i])
        R, Z, gt, edge, axis = d3d_frame(t, k)
        pa, pe = norm_from_edge(gt, R, Z, edge, axis)
        RR, ZZ = np.meshgrid(R, Z)
        lo, hi = edge.min(0) - 0.08, edge.max(0) + 0.08
        near = (RR > lo[0]) & (RR < hi[0]) & (ZZ > lo[1]) & (ZZ < hi[1])
        ax.contour(R, Z, np.where(near, psi_norm(gt, pa, pe), np.nan), levels=levels[:-1], colors=INK,
                   linewidths=0.9)
        ax.plot(edge[:, 0], edge[:, 1], color=INK, lw=2)
        for b, c in ((sym, BLUE), (fin, ORANGE)):
            # Bench psi carries an additive offset; align means to compare shapes, as in flux_surfaces.png.
            p = b["psirz"][i].astype(float)
            p = p - np.nanmean(p) + np.nanmean(gt)
            ax.contour(R, Z, np.where(near, psi_norm(p, pa, pe), np.nan), levels=levels, colors=c,
                       linewidths=widths, linestyles=[DASH])
        ax.plot(*axis, "o", color=INK, ms=3.5)
        ax.set_aspect("equal")
        ax.set_xlim(0.95, 2.45)
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(f"DIII-D bench shot, t = {t['efit_times'][0][k]:.0f} ms")
        ax.set_xlabel("R (m)")
        ax.set_ylabel("Z (m)")
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.5)
        return ()

    FuncAnimation(fig, draw, frames=len(frames)).save(OUT / "diiid_bench.gif", dpi=110,
                                                       writer=PillowWriter(fps=fps))
    plt.close(fig)


def plasma_hero(runs, shot="shot_0000", fps=10):
    p = np.load(runs / "final" / "clomv_cache" / f"{shot}.npz")
    psi, bn = p["psirz"].astype(float), p["betaN"]
    frames = [mast_frame(f) for f in psi]
    coils = coil_polygons(geometry(MAST_GEOM))
    t = np.arange(len(psi))
    n = len(t)
    levels = np.round(np.arange(0.1, 1.0, 0.1), 1)
    cmap = LinearSegmentedColormap.from_list(
        "viridis_trunc", plt.get_cmap("viridis")(np.linspace(0.05, 0.9, 256))
    )
    norm = Normalize(0.0, 1.0)
    rc = {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "savefig.bbox": None,
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "text.color": "black",
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "axes.titleweight": "normal",
        "axes.linewidth": 0.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    }
    out_dir = OUT / "readme"
    out_dir.mkdir(parents=True, exist_ok=True)
    shot_id = shot.removeprefix("shot_")

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(4.6, 6.9))
        gs = fig.add_gridspec(
            2, 1, height_ratios=[4.5, 1.0], hspace=0.22,
            left=0.15, right=0.86, top=0.94, bottom=0.08,
        )
        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1])

        for poly in coils:
            ax_top.add_patch(Polygon(poly, closed=True, fc="#d9d9d9", ec="black", lw=0.4, zorder=3))
        ax_top.set_aspect("equal")
        ax_top.set_anchor("C")
        ax_top.set_xlim(0.0, 2.0)
        ax_top.set_ylim(-2.1, 2.1)
        ax_top.set_xlabel("$R$ (m)")
        ax_top.set_ylabel("$Z$ (m)")
        for s in ax_top.spines.values():
            s.set_zorder(7)
        txt_box = dict(facecolor="#ffffff", edgecolor="none", alpha=0.88, pad=0.8)
        # Caption above the axes, so no coil is hidden behind a text box.
        fig.text(0.5, 0.985, f"MAST, held-out shot {shot_id}: zero-shot prediction, trained on DIII-D",
                 ha="center", va="top", fontsize=9.5)
        frame_txt = ax_top.text(
            0.025, 0.02, "", transform=ax_top.transAxes, va="bottom", ha="left",
            fontsize=9, bbox=txt_box, zorder=6,
        )
        sm = ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax_top, fraction=0.045, pad=0.04, label=r"$\psi_N$")

        edge_line, = ax_top.plot([], [], color="black", lw=1.5, zorder=4)
        axis_mark, = ax_top.plot([], [], "+", color="black", ms=8, zorder=5)
        contours = []

        ax_bot.plot(t + 1, bn, color="#b0b0b0", lw=0.8, zorder=1)
        bn_line, = ax_bot.plot([], [], color="black", lw=1.3, zorder=2)
        bn_dot, = ax_bot.plot([], [], "o", color="#c0392b", ms=5, zorder=3)
        pad = 0.08 * max(float(bn.max() - bn.min()), 1e-6)
        ax_bot.set_xlim(0.5, n + 0.5)
        ax_bot.set_ylim(float(bn.min()) - pad, float(bn.max()) + pad)
        ax_bot.set_ylabel(r"$\beta_N$")
        ax_bot.set_xlabel("frame")

        def draw(k):
            for c in contours:
                c.remove()
            contours.clear()
            edge, axis, psin = frames[k]
            if edge is not None:
                vals = np.where(inside(edge, R_MAST, Z_MAST), psin, np.nan)
                cs = ax_top.contour(
                    R_MAST, Z_MAST, vals, levels=levels, cmap=cmap, norm=norm, linewidths=0.6, zorder=2,
                )
                contours.append(cs)
                edge_line.set_data(edge[:, 0], edge[:, 1])
                axis_mark.set_data([axis[0]], [axis[1]])
            else:
                edge_line.set_data([], [])
                axis_mark.set_data([], [])
            frame_txt.set_text(f"frame {k + 1} / {n}")
            bn_line.set_data(t[: k + 1] + 1, bn[: k + 1])
            bn_dot.set_data([k + 1], [bn[k]])
            return ()

        anim = FuncAnimation(fig, draw, frames=n)
        gif_path = out_dir / "plasma_shot.gif"
        anim.save(gif_path, dpi=100, writer=PillowWriter(fps=fps))
        if gif_path.stat().st_size > 3_000_000:
            anim.save(gif_path, dpi=90, writer=PillowWriter(fps=fps))
        draw(int(np.argmax(bn)))
        fig.savefig(out_dir / "plasma_shot.png", dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("FUSION_RUNS_DIR", "runs")))
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("FUSION_DATA_DIR", "data")))
    ap.add_argument("--only", choices=("all", "hero"), default="all")
    a = ap.parse_args()
    use()
    plt.rcParams["savefig.bbox"] = None  # animation frames need a fixed size
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = ["readme/plasma_shot.gif", "readme/plasma_shot.png"]
    if a.only == "all":
        mast_animation(a.runs)
        diiid_gif(a.runs, a.data)
        outputs = ["mast_flux.mp4", "mast_flux.gif", "mast_flux_poster.png", "diiid_bench.gif"] + outputs
    plasma_hero(a.runs)
    for n in outputs:
        print(n, f"{(OUT / n).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
