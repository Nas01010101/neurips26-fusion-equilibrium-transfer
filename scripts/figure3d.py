"""Figure 3 of the project page: two rotatable plotly scenes, written as plotly JSON.

fig3_machine.json: MAST's poloidal-field coils from the shot geometry, revolved into rings, the
  central solenoid, and Final 1's predicted plasma edge revolved through 270 degrees; the open
  quarter shows psi_N on the vertical slice at phi = 0.
fig3_flux.json: the same predicted frame as a height map, 1 - psi_N over (R, Z), so the magnetic
  axis is the peak and the plasma edge is the contour at height 0.

Only MAST coil geometry and our own prediction are read; no MAST equilibrium label is used.
Run: uv run --with plotly python scripts/figure3d.py [--runs DIR]
"""
import argparse
import base64
import json
import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pyarrow.parquet as pq
from figstyle import COIL, INK, MUTED, ORANGE
from figures import MAST_GEOM, OUT, R_MAST, Z_MAST, geometry, inside, mast_frame
from scipy.interpolate import RegularGridInterpolator

PSI_SCALE = [[0, "#123f7a"], [0.2, "#1d5fb4"], [0.4, "#4f86cc"], [0.6, "#8fb3e2"],
             [0.8, "#cbdcf1"], [1, "#eef3fa"]]
FONT = dict(family="IBM Plex Sans, system-ui, sans-serif", size=13, color=INK)


def fine(psin, edge, pad=0.12, step=0.015):
    """psi_N resampled on a 1.5 cm grid over the plasma's bounding box plus a margin.

    The 65x65 prediction grid has 3 cm x 6 cm cells, which shows as stair steps at the edge mask;
    linear resampling of psi_N (not of the mask) gives a smooth edge without inventing structure.
    """
    lo, hi = edge.min(0) - pad, edge.max(0) + pad
    r = np.arange(max(lo[0], R_MAST[0]), min(hi[0], R_MAST[-1]), step)
    z = np.arange(max(lo[1], Z_MAST[0]), min(hi[1], Z_MAST[-1]), step)
    f = RegularGridInterpolator((Z_MAST, R_MAST), np.nan_to_num(psin, nan=2.0))
    ZZ, RR = np.meshgrid(z, r, indexing="ij")
    return r, z, f(np.c_[ZZ.ravel(), RR.ravel()]).reshape(ZZ.shape), inside(edge, r, z)


def axis_box(**extra):
    hidden = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False,
                  title="", showspikes=False)
    return dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data", **extra)


def revolve(poly, phi0, phi1, n):
    """Vertices and triangles of a closed (R, Z) polygon swept from phi0 to phi1, with end caps.
    The caps make each cut face solid, as in a CAD section view."""
    poly = np.asarray(poly, float)
    m = len(poly)
    phi = np.linspace(phi0, phi1, n)
    P, K = np.meshgrid(phi, np.arange(m), indexing="ij")
    R, Z = poly[K, 0], poly[K, 1]
    v = np.c_[(R * np.cos(P)).ravel(), (R * np.sin(P)).ravel(), Z.ravel()]
    i, j, k = [], [], []
    for a in range(n - 1):
        for b in range(m):
            p0, p1 = a * m + b, a * m + (b + 1) % m
            q0, q1 = p0 + m, p1 + m
            i += [p0, p0]; j += [p1, q1]; k += [q1, q0]
    for a in (0, n - 1):  # fan caps; coil sections and the solenoid are convex
        for b in range(1, m - 1):
            i.append(a * m); j.append(a * m + b); k.append(a * m + b + 1)
    return v, np.array([i, j, k])


def merged_mesh(polys, phi0, phi1, n, **kw):
    vs, fs, off = [], [], 0
    for poly in polys:
        v, f = revolve(poly, phi0, phi1, n)
        vs.append(v); fs.append(f + off); off += len(v)
    v, f = np.vstack(vs), np.hstack(fs)
    return go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[0], j=f[1], k=f[2], **kw)


def coil_boxes(g, names):
    """One rectangle per poloidal-field coil: the bounding box of its EFIT filaments."""
    groups = {}
    for nm, r, z, w, h in zip(names, g["coil_R"], g["coil_Z"], g["coil_width"], g["coil_height"]):
        groups.setdefault(nm.rstrip("0123456789_"), []).append((r - w / 2, r + w / 2, z - h / 2, z + h / 2))
    out = {}
    for key, b in groups.items():
        b = np.array(b)
        r0, r1, z0, z1 = b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()
        out[key] = np.array([[r0, z0], [r1, z0], [r1, z1], [r0, z1]])
    return out


def contour_path(r, z, field, level):
    """Longest closed contour of field at level, as (R, Z) points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cs = plt.contour(r, z, field, levels=[level])
    paths = [p for p in cs.allsegs[0] if len(p) > 20]
    plt.close("all")
    return max(paths, key=len)


def field_lines(r, z, pf, q95, level=0.95, n_lines=44, span=1.5 * np.pi):
    """Field lines on the psi_N = level surface, with the pitch set by the predicted q95.

    On a flux surface a field line obeys dphi/dl = F / (R^2 B_p) = F / (R |grad psi|), with F
    constant on the surface. Fixing the one-turn integral to 2 pi q95 sets F, so only our psi map
    and q95 enter; |grad psi_N| can replace |grad psi| because the scale cancels. The handedness
    depends on the current and field directions, which the prediction does not give.
    """
    c = contour_path(r, z, pf, level)
    c = np.vstack([c, c[:1]])
    gz, gr = np.gradient(pf, z, r)
    gi = RegularGridInterpolator((z, r), np.hypot(gr, gz))
    dl = np.hypot(*np.diff(c, axis=0).T)
    mid = (c[1:] + c[:-1]) / 2
    G = np.r_[0, np.cumsum(dl / (mid[:, 0] * gi(mid[:, ::-1])))]
    phi_of = 2 * np.pi * q95 * G / G[-1]
    xs, ys, zs = [], [], []
    L = len(c) - 1
    for s in np.linspace(0, L, n_lines, endpoint=False).astype(int):
        idx = (s + np.arange(3 * L)) % L
        turns = (s + np.arange(3 * L)) // L
        ph = phi_of[idx] + turns * phi_of[-1] - phi_of[s]
        keep = ph <= span
        ph, pts = ph[keep], c[idx[keep]]
        xs += [*(pts[:, 0] * np.cos(ph)), None]
        ys += [*(pts[:, 0] * np.sin(ph)), None]
        zs += [*pts[:, 1], None]
    return xs, ys, zs


def machine(g, names, edge, psin, q95, chord):
    cut = 1.5 * np.pi  # everything spans 0..270 degrees, leaving one quarter open
    light = dict(ambient=0.45, diffuse=0.75, specular=0.35, roughness=0.45, fresnel=0.1)
    lpos = dict(x=1.5e3, y=-2e3, z=2.5e3)
    traces = []
    boxes = coil_boxes(g, names)
    pf = [b for k, b in boxes.items() if k != "sol"]
    traces.append(merged_mesh(pf, 0, cut, 49, color=COIL, flatshading=False, lighting=light,
                              lightposition=lpos, name="poloidal-field coils", hoverinfo="name"))
    traces.append(merged_mesh([boxes["sol"]], 0, cut, 49, color="#9a9fa5", lighting=light,
                              lightposition=lpos, name="central solenoid", hoverinfo="name"))
    # psi_N on both cut faces, inside the edge only.
    r, z, pff, inn = fine(psin, edge, pad=0.02, step=0.02)
    RR, ZZ = np.meshgrid(r, z)
    RR, ZZ = np.where(inn, RR, np.nan), np.where(inn, ZZ, np.nan)
    vals = np.where(inn, np.clip(pff, 0, 1), np.nan)
    for ang in (0.0, cut):
        traces.append(go.Surface(x=RR * np.cos(ang), y=RR * np.sin(ang), z=ZZ, surfacecolor=vals,
                                 cmin=0, cmax=1, colorscale=PSI_SCALE, showscale=False,
                                 lighting=dict(ambient=0.9, diffuse=0.2), name="ψN on the cut face",
                                 hovertemplate="Z %{z:.2f} m<br>ψN %{surfacecolor:.2f}<extra></extra>"))
    # Plasma edge as a thin translucent shell so the field lines inside it stay visible.
    e = edge[:: max(1, len(edge) // 120)]
    e = np.vstack([e, e[:1]])
    phi = np.linspace(0, cut, 73)
    P, I = np.meshgrid(phi, np.arange(len(e)))
    traces.append(go.Surface(x=e[I, 0] * np.cos(P), y=e[I, 0] * np.sin(P), z=e[I, 1],
                             colorscale=[[0, ORANGE], [1, ORANGE]], showscale=False, opacity=0.08,
                             name="predicted plasma edge", hoverinfo="name",
                             lighting=dict(ambient=0.8, diffuse=0.4, specular=0.1)))
    for ang in (0.0, cut):
        traces.append(go.Scatter3d(x=e[:, 0] * np.cos(ang), y=e[:, 0] * np.sin(ang), z=e[:, 1],
                                   mode="lines", line=dict(color=ORANGE, width=6), hoverinfo="skip"))
    fx, fy, fz = field_lines(r, z, np.where(inn, pff, 2.0), q95)
    traces.append(go.Scatter3d(x=fx, y=fy, z=fz, mode="lines", line=dict(color="#7a2a06", width=3),
                               name=f"field lines on ψN = 0.95 (q95 = {q95:.1f})", hoverinfo="name"))
    # Thomson scattering laser path along the midplane, at phi = 0 (the chord positions are real).
    traces.append(go.Scatter3d(x=[chord[0].min(), chord[0].max()], y=[-0.03, -0.03], z=[chord[1].mean()] * 2,
                               mode="lines", line=dict(color="#1f7a3a", width=6),
                               name="Thomson laser path", hoverinfo="name"))
    fig = go.Figure(traces)
    fig.update_layout(scene=axis_box(camera=dict(eye=dict(x=0.95, y=-1.25, z=0.75),
                                                 center=dict(x=0, y=0, z=-0.05))),
                      showlegend=False, margin=dict(l=0, r=0, t=0, b=0), font=FONT,
                      paper_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(font=FONT))
    return fig


def flux(edge, axis, psin):
    r, z, pf, inn = fine(psin, edge)
    hgt = np.where(inn, np.clip(1 - pf, 0, 1), 0.0)
    col = np.where(inn, np.clip(pf, 0, 1), 1.0)
    fig = go.Figure([
        go.Surface(x=r, y=z, z=hgt, surfacecolor=col, cmin=0, cmax=1,
                   colorscale=PSI_SCALE, showscale=False,
                   contours=dict(z=dict(show=True, start=0.15, end=0.9, size=0.15, color="white", width=1)),
                   hovertemplate="R %{x:.2f} m<br>Z %{y:.2f} m<br>1 − ψN %{z:.2f}<extra></extra>",
                   lighting=dict(ambient=0.7, diffuse=0.6, specular=0.1)),
        go.Scatter3d(x=edge[:, 0], y=edge[:, 1], z=np.full(len(edge), 0.01), mode="lines",
                     line=dict(color=ORANGE, width=7), name="plasma edge", hoverinfo="name"),
        go.Scatter3d(x=[axis[0]], y=[axis[1]], z=[1.0], mode="markers+text", text=["magnetic axis"],
                     textposition="top center", marker=dict(size=5, color=INK),
                     textfont=dict(color=INK, size=13), hoverinfo="skip"),
    ])
    ticks = dict(showbackground=False, gridcolor="#e2e4e7", zeroline=False, color=MUTED,
                 tickfont=dict(size=11))
    fig.update_layout(scene=dict(xaxis=dict(title="R (m)", **ticks), yaxis=dict(title="Z (m)", **ticks),
                                 zaxis=dict(title="1 − ψN", range=[0, 1.15], **ticks),
                                 aspectmode="manual",
                                 aspectratio=dict(x=1, y=float(np.ptp(z) / np.ptp(r)), z=0.8),
                                 camera=dict(eye=dict(x=1.85, y=-1.3, z=1.0))),
                      showlegend=False, margin=dict(l=10, r=10, t=10, b=10), font=FONT,
                      paper_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(font=FONT))
    return fig


def compact(fig):
    """Plotly JSON with floats rounded to 3 decimals (1 mm): the page fetches it, so size matters."""
    d = json.loads(fig.to_json())

    def r(o):
        if isinstance(o, float):
            return round(o, 3)
        if isinstance(o, list):
            return [r(v) for v in o]
        if isinstance(o, dict) and "bdata" in o:  # plotly>=6 typed-array encoding -> plain lists
            a = np.frombuffer(base64.b64decode(o["bdata"]), dtype=o["dtype"]).astype(float)
            if "shape" in o:
                a = a.reshape([int(n) for n in str(o["shape"]).split(",")])
            return np.where(np.isfinite(a), np.round(a, 3), None).tolist()
        if isinstance(o, dict):
            return {k: r(v) for k, v in o.items() if k != "template"}
        return o
    return json.dumps(r(d), separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("FUSION_RUNS_DIR", "runs")))
    ap.add_argument("--shot", default="shot_0000")
    a = ap.parse_args()
    p = np.load(a.runs / "final" / "clomv_cache" / f"{a.shot}.npz")
    k = int(np.argmax(p["betaN"]))  # same frame as the Figure 1 poster
    edge, axis, psin = mast_frame(p["psirz"][k].astype(float))
    names = pq.read_table(MAST_GEOM, columns=["coil_name"]).slice(0, 1).to_pydict()["coil_name"][0]
    g = geometry(MAST_GEOM)
    chord = (g["thomson_chord_R"], g["thomson_chord_Z"])
    for name, fig in (("fig3_machine.json", machine(g, names, edge, psin, float(p["q95"][k]), chord)),
                      ("fig3_flux.json", flux(edge, axis, psin))):
        (OUT / name).write_text(compact(fig))
        print(name, f"{(OUT / name).stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
