"""Export DIII-D and MAST side by side, on one metre scale, for the 3D domain-shift view.

Writes docs/figures/machines3d.json. Per machine: the poloidal-field coil cross-sections, the
Thomson scattering points, one equilibrium as flux-surface contours at fixed psi_N levels, its
magnetic axis, and its shape (major radius R0, minor radius a, elongation kappa, volume) with
q95 and betaN. The page revolves these about R = 0 (docs/machines.js).

Data rule: DIII-D uses a training-set EFIT label, which the challenge allows. MAST uses only our
prediction (clomv_cache) and the coil_* and thomson_chord_* columns of the starter shot file.

    uv run --no-project --with numpy --with pyarrow --with matplotlib --with scipy \
        python scripts/machines3d.py
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import RegularGridInterpolator

from figure3d import coil_boxes, contour_path
from figures import (D3D_COLS, MAST_GEOM, OUT, R_MAST, Z_MAST, coil_polygons, d3d_frame, geometry,
                     mast_frame, norm_from_edge, psi_norm)
from replay3d import LEVELS, resample, shape

rd = lambda v: [round(float(x), 3) for x in np.ravel(v)]


def fine(R, Z, psin, edge, pad=0.12, step=0.015):
    """psi_N on a 1.5 cm grid over the plasma's bounding box, for any source grid (R, Z)."""
    lo, hi = edge.min(0) - pad, edge.max(0) + pad
    r = np.arange(max(lo[0], R[0]), min(hi[0], R[-1]), step)
    z = np.arange(max(lo[1], Z[0]), min(hi[1], Z[-1]), step)
    f = RegularGridInterpolator((Z, R), np.nan_to_num(psin, nan=2.0))
    ZZ, RR = np.meshgrid(z, r, indexing="ij")
    return r, z, f(np.c_[ZZ.ravel(), RR.ravel()]).reshape(ZZ.shape)


def entry(name, label, R, Z, psin, edge, axis, coils, g, q95, betan):
    r, z, pf = fine(R, Z, psin, edge)
    cs = [resample(contour_path(r, z, pf, lv), axis) for lv in LEVELS] + [resample(edge, axis)]
    return dict(name=name, label=label, axis=rd(axis), c=[rd(c) for c in cs],
                coils=[rd(p) for p in coils], thomson=dict(R=rd(g["thomson_chord_R"]), Z=rd(g["thomson_chord_Z"])),
                q95=round(float(q95), 2), betaN=round(float(betan), 2),
                **{k: round(float(v), 3) for k, v in shape(edge).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("FUSION_RUNS_DIR", "runs")))
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("FUSION_DATA_DIR", "data")))
    ap.add_argument("--d3d-shot", default="d3d_shot_5201c7c69e")
    ap.add_argument("--mast-shot", default="shot_0000")
    a = ap.parse_args()

    f = a.data / "data" / "diii_d_train" / f"{a.d3d_shot}.parquet"
    t = pq.read_table(f, columns=D3D_COLS + ["efit_q95", "efit_beta_n"]).to_pydict()
    k = len(t["efit_times"][0]) // 2
    Rd, Zd, psid, edge_d, axis_d = d3d_frame(t, k)
    pa, pe = norm_from_edge(psid, Rd, Zd, edge_d, axis_d)
    gd = geometry(f)
    d3d = entry("DIII-D", "training data: EFIT equilibrium", Rd, Zd, psi_norm(psid, pa, pe), edge_d, axis_d,
                coil_polygons(gd), gd, t["efit_q95"][0][k], t["efit_beta_n"][0][k])

    p = np.load(a.runs / "final" / "clomv_cache" / f"{a.mast_shot}.npz")
    j = len(p["psirz"]) // 2
    edge_m, axis_m, psin_m = mast_frame(p["psirz"][j].astype(float))
    gm = geometry(MAST_GEOM)
    names = pq.read_table(MAST_GEOM, columns=["coil_name"]).slice(0, 1).to_pydict()["coil_name"][0]
    mast = entry("MAST", "test: our prediction", R_MAST, Z_MAST, psin_m, edge_m, axis_m,
                 list(coil_boxes(gm, names).values()), gm, p["q95"][j], p["betaN"][j])

    out = dict(levels=[*LEVELS, 1.0], n=len(d3d["c"][0]) // 2, machines=[d3d, mast])
    path = OUT / "machines3d.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    for m in out["machines"]:
        print(m["name"], {k: m[k] for k in ("R0", "a", "kappa", "V", "q95", "betaN")}, len(m["coils"]), "coils")
    print(path.name, f"{path.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
