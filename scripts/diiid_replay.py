"""Export DIII-D EFIT surfaces sampled across the training shot in the TwinEq replay.

uv run --with plotly python scripts/diiid_replay.py /path/to/d3d_shot_5201c7c69e.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from contourpy import contour_generator
from figures import D3D_COLS, OUT, d3d_frame, norm_from_edge, psi_norm
from machines3d import fine
from matplotlib.path import Path as Polygon
from replay3d import LEVELS, resample


def export(shot):
    data = pq.read_table(shot, columns=D3D_COLS).to_pydict()
    times = data["efit_times"][0]
    target = json.loads((OUT / "shot_replay.json").read_text())
    samples = 2 * len(target["frames"]) - 1
    frames = []
    for i in np.rint(np.linspace(0, len(times)-1, samples)).astype(int):
        r, z, flux, edge, axis = d3d_frame(data, i)
        axis_flux, edge_flux = norm_from_edge(flux, r, z, edge, axis)
        r, z, field = fine(r, z, psi_norm(flux, axis_flux, edge_flux), edge)
        generator = contour_generator(x=r, y=z, z=field)
        surfaces = []
        for level in LEVELS:
            rings = [p for p in generator.lines(level) if len(p) > 3 and
                     np.allclose(p[0], p[-1]) and Polygon(p).contains_point(axis)]
            if not rings:
                raise ValueError(f"Missing closed flux surface at {times[i]} ms, level {level}")
            surfaces.append(max(rings, key=len))
        surfaces.append(edge)
        contours = [resample(p, axis).ravel().round(3).tolist() for p in surfaces]
        frames.append({"time_ms": times[i], "axis": axis.round(3).tolist(), "c": contours})
    return {"shot": shot.stem, "levels": [*LEVELS, 1.0], "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    args = parser.parse_args()
    (OUT / "diiid_replay.json").write_text(json.dumps(export(args.shot), separators=(",", ":"), allow_nan=False))
