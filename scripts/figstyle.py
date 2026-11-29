"""Shared matplotlib style for the project figures.

IBM Plex Sans is loaded from scripts/fonts (SIL Open Font License) so the figures use the same face
as the project page. Colours are the page's tokens. PSI is a single-hue sequential ramp for the
normalised flux psi_N, light at the plasma edge and dark at the magnetic axis.
"""
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

FONTS = Path(__file__).with_name("fonts")
PAPER = "#fcfcfb"
INK, MUTED, GRID, FAINT = "#121314", "#4f5357", "#e2e4e7", "#b4b9be"
BLUE, ORANGE = "#1d5fb4", "#eb6834"
BLUE_SOFT, ORANGE_SOFT = "#c3d6ef", "#f6c9b4"
COIL = "#5b6168"
PSI = LinearSegmentedColormap.from_list(
    "psi_n", ["#123f7a", "#1d5fb4", "#4f86cc", "#8fb3e2", "#cbdcf1", "#eef3fa"])


def use():
    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "font.family": "IBM Plex Sans", "font.size": 10, "mathtext.fontset": "custom",
        "mathtext.rm": "IBM Plex Sans", "mathtext.it": "IBM Plex Sans:italic",
        "axes.edgecolor": FAINT, "axes.labelcolor": MUTED, "axes.labelsize": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": 600, "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8,
        "ytick.major.width": 0.8, "legend.frameon": False, "legend.fontsize": 9,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "savefig.dpi": 240, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
        "svg.fonttype": "none",
    })


def draw_coils(ax, R, Z, W, H, color=COIL):
    """Coil cross-sections as filled rectangles centred on (R, Z), in metres."""
    for r, z, w, h in zip(R, Z, W, H):
        ax.add_patch(Rectangle((r - w / 2, z - h / 2), w, h, fc=color, ec="none", zorder=3))


def psi_norm(psi, psi_axis, psi_edge):
    return (np.asarray(psi, float) - psi_axis) / (psi_edge - psi_axis)


def inside(edge, R, Z):
    """(nZ, nR) bool: grid nodes inside the closed edge polygon."""
    from matplotlib.path import Path as MPath
    RR, ZZ = np.meshgrid(R, Z)
    return MPath(edge).contains_points(np.c_[RR.ravel(), ZZ.ravel()]).reshape(RR.shape)
