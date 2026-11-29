"""Export one predicted MAST shot, frame by frame, for the 3D replay on the project page.

Writes docs/figures/shot_replay.json. Per frame: flux-surface contours at fixed psi_N levels,
the field-line phase along the psi_N = 0.95 surface, the magnetic axis, and q95 and betaN; plus
the static coil boxes and the Thomson chord. The page rebuilds the 3D geometry from these
(docs/figure.js), so the file stays small enough to fetch.

Data rule: only our predictions (clomv_cache) and the coil_* and thomson_chord_* columns of the
MAST shot file are read. No MAST equilibrium, magnetics or profile column enters.

    uv run --no-project --with numpy --with pyarrow --with matplotlib --with scipy \
        python scripts/replay3d.py
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from figure3d import coil_boxes, contour_path, fine
from figures import MAST_GEOM, OUT, geometry, mast_frame
from scipy.interpolate import RegularGridInterpolator

LEVELS = (0.2, 0.4, 0.6, 0.8, 0.95)  # interior surfaces; the edge (psi_N = 1) is added last
N = 96  # points per contour


def resample(c, axis, n=N):
    """Closed contour as n points equally spaced in arc length, counter-clockwise in (R, Z),
    starting at the outboard crossing of the axis height, so frames share one parameterisation
    and the page can blend between them."""
    area = 0.5 * np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])
    if area < 0:
        c = c[::-1]
    out = (c[:, 0] > axis[0])
    k = np.flatnonzero(out)[np.argmin(np.abs(c[out, 1] - axis[1]))]
    c = np.vstack([np.roll(c, -k, axis=0), np.roll(c, -k, axis=0)[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]


def phase(c, r, z, pf):
    """Fraction of one poloidal turn of toroidal angle accumulated along contour c.

    On a flux surface dphi/dl = F / (R |grad psi|), so the cumulative integral of
    1 / (R |grad psi_N|), normalised to 1 over the turn, times 2 pi q95 gives phi. The page
    applies q95; this function needs only the predicted map.
    """
    gz, gr = np.gradient(pf, z, r)
    gi = RegularGridInterpolator((z, r), np.hypot(gr, gz), bounds_error=False, fill_value=None)
    cc = np.vstack([c, c[:1]])
    dl = np.hypot(*np.diff(cc, axis=0).T)
    mid = (cc[1:] + cc[:-1]) / 2
    G = np.r_[0, np.cumsum(dl / (mid[:, 0] * gi(mid[:, ::-1])))]
    return G[:-1] / G[-1]


def shape(edge):
    """Elongation, minor radius, major radius and volume of the predicted plasma edge.
    Volume uses Pappus' theorem: 2 pi times the area times the R of its centroid."""
    r, z = edge[:, 0], edge[:, 1]
    a = (r.max() - r.min()) / 2
    x, y = np.r_[r, r[0]], np.r_[z, z[0]]
    cr = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = cr.sum() / 2
    rc = ((x[:-1] + x[1:]) * cr).sum() / (6 * area)
    return dict(kappa=(z.max() - z.min()) / (2 * a), a=a, R0=(r.max() + r.min()) / 2,
                V=2 * np.pi * abs(area) * rc)


def frame(psi, q95, betan):
    edge, axis, psin = mast_frame(psi)
    if edge is None:
        return None
    r, z, pf, _ = fine(psin, edge)
    cs = [resample(contour_path(r, z, pf, lv), axis) for lv in LEVELS] + [resample(edge, axis)]
    rd = lambda v: [round(float(x), 3) for x in np.ravel(v)]
    return dict(q95=round(float(q95), 3), betaN=round(float(betan), 4), axis=rd(axis),
                c=[rd(c) for c in cs], f=rd(phase(cs[LEVELS.index(0.95)], r, z, pf)),
                **{k: round(float(v), 4) for k, v in shape(edge).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("FUSION_RUNS_DIR", "runs")))
    ap.add_argument("--shot", default="shot_0000")
    a = ap.parse_args()
    p = np.load(a.runs / "final" / "clomv_cache" / f"{a.shot}.npz")
    names = pq.read_table(MAST_GEOM, columns=["coil_name"]).slice(0, 1).to_pydict()["coil_name"][0]
    g = geometry(MAST_GEOM)
    boxes = coil_boxes(g, names)
    frames = [frame(p["psirz"][k].astype(float), p["q95"][k], p["betaN"][k]) for k in range(len(p["q95"]))]
    rd = lambda v: [round(float(x), 3) for x in np.ravel(v)]
    out = dict(shot=a.shot, levels=[*LEVELS, 1.0], n=N,
               coils={k: rd([b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()]) for k, b in boxes.items()},
               chord=dict(R=rd(g["thomson_chord_R"]), Z=rd(g["thomson_chord_Z"])), frames=frames)
    path = OUT / "shot_replay.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(path.name, f"{path.stat().st_size / 1e3:.0f} kB", sum(f is None for f in frames), "empty frames of", len(frames))


if __name__ == "__main__":
    main()
