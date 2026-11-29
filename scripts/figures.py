"""Figures for the README, methods report and project page, from the Bench A outputs (MAST pipeline
run on 300 labelled DIII-D shots, docs/BENCH.md) and the zero-shot MAST predictions. Writes PNGs to
docs/figures/. Style (font, colours, flux ramp) lives in figstyle.py.

  python scripts/figures.py [--runs $FUSION_RUNS_DIR] [--data $FUSION_DATA_DIR]

Machine geometry: DIII-D coils and Thomson chords come from the training parquet. MAST coils and
Thomson chords come from the organisers' example shot in vendor/starter/parquet_data; only its
coil_* and thomson_chord_* columns are read, never its EFIT columns (no MAST equilibrium data).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from figstyle import (
    BLUE,
    BLUE_SOFT,
    COIL,
    FAINT,
    GRID,
    INK,
    MUTED,
    ORANGE,
    ORANGE_SOFT,
    PSI,
    inside,
    psi_norm,
    use,
)
from matplotlib.patches import Polygon
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
MAST_GEOM = ROOT / "vendor" / "starter" / "parquet_data" / "mast_shot_28348.parquet"
R_MAST, Z_MAST = np.linspace(0.06, 2.0, 65), np.linspace(-2.0, 2.0, 65)
GEOM_COLS = ["coil_R", "coil_Z", "coil_width", "coil_height", "coil_angle1", "coil_angle2",
             "thomson_chord_R", "thomson_chord_Z"]

# Pipeline stages in build order; labels name what each step adds.
STAGES = [
    ("sym", "physics solve alone"),
    ("iter4", "+ edge iterated"),
    ("clo4", "+ closure"),
    ("twin_b75pv", "solve, twin correction (blended), shift"),
    ("clo4_b75pv", "+ closure = Final 3"),
    ("twin_mpv", "solve, twin correction (per mode), shift = Final 2"),
    ("clo4_mpv", "+ closure = Final 1"),
]


def style(ax):
    """Kept for animations.py; rcParams in figstyle.use() now carry the axis style."""
    ax.tick_params(colors=MUTED)


def geometry(path):
    g = pq.read_table(path, columns=GEOM_COLS).slice(0, 1).to_pydict()
    return {k: np.asarray(v[0], float) for k, v in g.items()}


def coil_polygons(g):
    """EFIT coil cross-sections: a parallelogram per coil, sheared by angle1 (in Z) and angle2
    (in R) as in the EFIT F-coil convention; zero angles give a rectangle."""
    out = []
    for r, z, w, h, a1, a2 in zip(g["coil_R"], g["coil_Z"], g["coil_width"], g["coil_height"],
                                  g["coil_angle1"], g["coil_angle2"]):
        t1 = np.tan(np.radians(a1))
        t2 = 1 / np.tan(np.radians(a2)) if a2 else 0.0
        out.append(np.c_[[r - w / 2 - h / 2 * t2, r + w / 2 - h / 2 * t2,
                          r + w / 2 + h / 2 * t2, r - w / 2 + h / 2 * t2],
                         [z - h / 2 - w / 2 * t1, z - h / 2 + w / 2 * t1,
                          z + h / 2 + w / 2 * t1, z + h / 2 - w / 2 * t1]])
    return out


def draw_machine(ax, g):
    for poly in coil_polygons(g):
        ax.add_patch(Polygon(poly, closed=True, fc=COIL, ec="none", zorder=3))
    ax.plot(g["thomson_chord_R"][::2], g["thomson_chord_Z"][::2], ".", color=MUTED, ms=1.8, zorder=4)


def norm_from_edge(psi, R, Z, edge, axis_rz):
    f = RegularGridInterpolator((Z, R), psi, bounds_error=False)
    return float(f([axis_rz[::-1]])[0]), float(np.nanmean(f(edge[:, ::-1])))


def mast_frame(psi):
    """Edge, axis and psi_N of one predicted MAST frame. The edge comes from the scorer's LCFS
    finder with a geometric mask (R > 0.25 m); the axis is the flux maximum inside it."""
    sys.path.insert(0, str(ROOT / "vendor" / "starter" / "fusion_scoring"))
    from lcfs import extract_lcfs
    mask = np.meshgrid(R_MAST, Z_MAST)[0] > 0.25
    edge = extract_lcfs(psi, R_MAST, Z_MAST, "MAST", mask, mask.astype(float))
    if edge is None:
        return None, None, None
    inner = np.where(inside(edge, R_MAST, Z_MAST), psi, np.nan)
    iz, ir = np.unravel_index(np.nanargmax(inner), inner.shape)
    axis = np.array([R_MAST[ir], Z_MAST[iz]])
    pa, pe = norm_from_edge(psi, R_MAST, Z_MAST, edge, axis)
    return edge, axis, psi_norm(psi, pa, pe)


def fill_plasma(ax, R, Z, psin, edge):
    vals = np.where(inside(edge, R, Z), np.clip(psin, 0, 1), np.nan)
    return ax.contourf(R, Z, vals, levels=np.linspace(0, 1, 21), cmap=PSI, zorder=1)


def stages_figure(runs):
    S, boot = {}, {}
    for name in ("bench300_finals_cmac.json", "bench300_finals_cmac2.json"):
        d = json.load(open(runs / "final" / name))
        S.update(d["S"])
        boot.update({k: np.asarray(v) for k, v in d["boot_S"].items()})
    y = np.arange(len(STAGES))[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    base = S["sym"]
    ax.axvline(base, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    for yi, (k, label) in zip(y, STAGES):
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        final = "Final" in label
        ax.plot([lo, hi], [yi, yi], color=ORANGE_SOFT if final else BLUE_SOFT, lw=6,
                solid_capstyle="round", zorder=1)
        ax.scatter([S[k]], [yi], s=58, color=ORANGE if final else BLUE, zorder=2,
                   edgecolor="white", linewidth=1.8)
        ax.text(hi + 0.0025, yi, f"{S[k]:.3f}", va="center", fontsize=9, color=INK,
                fontweight=600 if final else 400)
    ax.set_yticks(y, [lab for _, lab in STAGES], fontsize=9.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("score S on 300 DIII-D bench shots (dot), with 95% bootstrap interval (bar)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.008)
    fig.savefig(OUT / "pipeline_stages.png")
    plt.close(fig)


def d3d_frame(t, k):
    R, Z = np.asarray(t["efit_grid_R"][0]), np.asarray(t["efit_grid_Z"][0])
    psi = np.asarray(t["efit_psirz"][0][k], float)
    n = int(t["efit_lcfs_n"][0][k])
    edge = np.c_[t["efit_lcfs_r"][0][k][:n], t["efit_lcfs_z"][0][k][:n]]
    axis = np.array([t["efit_r_axis"][0][k], t["efit_z_axis"][0][k]])
    return R, Z, psi, edge, axis


D3D_COLS = ["efit_grid_R", "efit_grid_Z", "efit_psirz", "efit_times", "efit_lcfs_n", "efit_lcfs_r",
            "efit_lcfs_z", "efit_r_axis", "efit_z_axis"]


def flux_figure(runs, data, shots, frame=4):
    """EFIT against the bare solve and Final 1 on three bench shots, drawn at psi_N = 0.25, 0.5,
    0.75 and the edge (psi_N = 1, thicker). psi_N uses EFIT's axis and edge flux for all three."""
    levels = [0.25, 0.5, 0.75, 1.0]
    widths = [0.9, 0.9, 0.9, 2.0]
    variants = [("sym", "physics solve alone", BLUE), ("clo4_mpv", "Final 1 pipeline", ORANGE)]
    fig, axes = plt.subplots(1, len(shots), figsize=(3.1 * len(shots), 4.6), sharey=True)
    for ax, shot in zip(np.atleast_1d(axes), shots):
        t = pq.read_table(data / "data" / "diii_d_train" / f"{shot}.parquet", columns=D3D_COLS).to_pydict()
        b = np.load(runs / "benchC" / "sym" / f"{shot}.npz")
        k = int(b["frames"][min(frame, len(b["frames"]) - 1)])
        i = int(np.where(b["frames"] == k)[0][0])
        R, Z, gt, edge, axis = d3d_frame(t, k)
        pa, pe = norm_from_edge(gt, R, Z, edge, axis)
        # Draw only near the plasma: outside a box 8 cm around EFIT's edge the psi_N = 1 level
        # continues as separatrix legs and private-flux loops that would clutter the comparison.
        RR, ZZ = np.meshgrid(R, Z)
        lo, hi = edge.min(0) - 0.08, edge.max(0) + 0.08
        near = (RR > lo[0]) & (RR < hi[0]) & (ZZ > lo[1]) & (ZZ < hi[1])
        clip = lambda a: np.where(near, a, np.nan)
        ax.contour(R, Z, clip(psi_norm(gt, pa, pe)), levels=levels[:-1], colors=INK, linewidths=0.9, zorder=3)
        ax.plot(edge[:, 0], edge[:, 1], color=INK, lw=2.0, zorder=3)
        for v, _, c in variants:
            p = np.load(runs / "benchC" / v / f"{shot}.npz")["psirz"][i].astype(float)
            # The bench stores psi up to an additive offset; align means inside the grid to compare shapes.
            p = p - np.nanmean(p) + np.nanmean(gt)
            ax.contour(R, Z, clip(psi_norm(p, pa, pe)), levels=levels, colors=c, linewidths=widths,
                       linestyles=[(0, (4, 2.5))], zorder=4)
        ax.plot(*axis, "o", color=INK, ms=3.5, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(0.95, 2.45)
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(f"shot {shot[-10:]}, t = {t['efit_times'][0][k]:.0f} ms", fontsize=9.5,
                     fontweight=400, color=MUTED)
        ax.set_xlabel("R (m)")
    np.atleast_1d(axes)[0].set_ylabel("Z (m)")
    handles = [plt.Line2D([], [], color=INK, lw=2, label="EFIT (training label)")] + [
        plt.Line2D([], [], color=c, lw=2, ls=(0, (4, 2.5)), label=lab) for _, lab, c in variants]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "flux_surfaces.png")
    plt.close(fig)


def mast_figure(runs, shots=("shot_0000", "shot_0500", "shot_1000")):
    """Final 1's zero-shot MAST flux at mid-shot, plus that shot's q95 and betaN traces. No MAST label
    exists to overlay."""
    g = geometry(MAST_GEOM)
    fig = plt.figure(figsize=(10, 4.8))
    gs = fig.add_gridspec(2, len(shots) + 2, width_ratios=[1] * len(shots) + [0.12, 1.3])
    for j, shot in enumerate(shots):
        psi = np.load(runs / "final" / "clomv_cache" / f"{shot}.npz")["psirz"]
        psi = psi[len(psi) // 2].astype(float)
        edge, axis, psin = mast_frame(psi)
        ax = fig.add_subplot(gs[:, j])
        draw_machine(ax, g)
        if edge is not None:
            fill_plasma(ax, R_MAST, Z_MAST, psin, edge)
            ax.plot(edge[:, 0], edge[:, 1], color=ORANGE, lw=1.8, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(0, 2.0)
        ax.set_ylim(-2.1, 2.1)
        ax.set_title(f"private shot {shot[-4:]}", fontsize=9.5, fontweight=400, color=MUTED)
        ax.set_xlabel("R (m)")
        if j == 0:
            ax.set_ylabel("Z (m)")
    p = np.load(runs / "final" / "clomv_cache" / f"{shots[0]}.npz")
    for row, (key, lab) in enumerate((("q95", "q95"), ("betaN", "βN"))):
        ax = fig.add_subplot(gs[row, -1])
        ax.plot(np.arange(len(p[key])), p[key], color=ORANGE, lw=2)
        ax.set_ylabel(lab)
        ax.grid(axis="y", color=GRID, lw=0.8)
        if row == 1:
            ax.set_xlabel(f"EFIT frame, shot {shots[0][-4:]}")
    fig.tight_layout()
    fig.savefig(OUT / "mast_predictions.png")
    plt.close(fig)


def machines_figure(runs, data, d3d_shot="d3d_shot_5201c7c69e", mast_shot="shot_0000"):
    """A DIII-D EFIT equilibrium next to our MAST prediction, on one metre scale from the machine
    axis (R = 0), with each machine's coils and Thomson scattering points from the dataset."""
    f = data / "data" / "diii_d_train" / f"{d3d_shot}.parquet"
    t = pq.read_table(f, columns=D3D_COLS).to_pydict()
    k = len(t["efit_times"][0]) // 2
    Rd, Zd, psid, edge_d, axis_d = d3d_frame(t, k)
    pa, pe = norm_from_edge(psid, Rd, Zd, edge_d, axis_d)
    psim = np.load(runs / "final" / "clomv_cache" / f"{mast_shot}.npz")["psirz"]
    psim = psim[len(psim) // 2].astype(float)
    edge_m, axis_m, psin_m = mast_frame(psim)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 5.4), sharey=True)
    panels = ((axes[0], geometry(f), Rd, Zd, psi_norm(psid, pa, pe), edge_d, axis_d, INK,
               "DIII-D: EFIT equilibrium (training label)"),
              (axes[1], geometry(MAST_GEOM), R_MAST, Z_MAST, psin_m, edge_m, axis_m, ORANGE,
               "MAST: our prediction (no label exists)"))
    for ax, g, R, Z, psin, edge, axis, c, title in panels:
        # Vacuum-region flux outside the plasma, as thin grey lines.
        ax.contour(R, Z, np.where(inside(edge, R, Z), np.nan, psin), levels=np.arange(1.2, 6, 0.4),
                   colors=FAINT, linewidths=0.5, zorder=0)
        cf = fill_plasma(ax, R, Z, psin, edge)
        ax.plot(edge[:, 0], edge[:, 1], color=c, lw=2.2, zorder=4)
        ax.plot(*axis, "o", color="white", ms=5, mec=INK, mew=1, zorder=5)
        draw_machine(ax, g)
        ax.axvline(0, color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(0, 2.75)
        ax.set_ylim(-2.1, 2.1)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("distance from machine axis R (m)")
    axes[0].set_ylabel("height Z (m)")
    note = dict(fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    axes[0].annotate("magnetic axis", axis_d, xytext=(1.2, -1.97), **note)
    axes[0].annotate("plasma edge", edge_d[np.argmax(edge_d[:, 1])], xytext=(1.0, 1.9), **note)
    axes[0].annotate("field coils", (2.55, 0.62), xytext=(2.2, 1.9), **note)
    axes[0].annotate("Thomson\nscattering\npoints", (1.94, -0.0), xytext=(2.3, -0.2), **note)
    axes[1].annotate("central solenoid", (0.15, 1.2), xytext=(0.6, 1.4), **note)
    cax = fig.add_axes([0.35, 0.04, 0.3, 0.018])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    cb.set_label("normalised flux ψN: 0 at the axis, 1 at the edge", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "two_machines.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("FUSION_RUNS_DIR", "runs")))
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("FUSION_DATA_DIR", "data")))
    ap.add_argument("--shots", nargs="+", default=["d3d_shot_0003ff34e7", "d3d_shot_5201c7c69e",
                                                   "d3d_shot_a007acef88"])
    a = ap.parse_args()
    use()
    OUT.mkdir(parents=True, exist_ok=True)
    stages_figure(a.runs)
    flux_figure(a.runs, a.data, a.shots)
    mast_figure(a.runs)
    machines_figure(a.runs, a.data)
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
