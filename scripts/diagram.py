"""Pipeline diagram for the project page and README (docs/figures/pipeline.png and .svg).

  python scripts/diagram.py

Grey boxes are physics steps, dashed white boxes are fitted on DIII-D EFIT labels; no step sees a
MAST label. Greyscale so it prints the same in colour and black and white.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import use
from figures import OUT
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, PAPER = "#141414", "#535353", "#ffffff"
PHYS, LEARN, NEUTRAL = "#d9d9d9", "#ffffff", "#f2f2f2"
DASH = dict(ec=MUTED, lw=1.1, ls=(0, (3, 2)))  # outline of learned boxes
STEPS = [  # (title, detail, fill)
    ("MAST inputs", "coils, Ip,\nThomson", NEUTRAL),
    ("Vacuum flux", "coil Green's\nfunctions", PHYS),
    ("Grad-Shafranov", "free boundary,\nedge from Thomson", PHYS),
    ("Closure", "profile\nexponent α", LEARN),
    ("Twin correction", "synthetic\nequilibria", LEARN),
    ("Vertical shift", "zero net\ncoil force", PHYS),
    ("Output", "ψ on 65×65,\nq95, βN", NEUTRAL),
]


def main():
    use()
    w, h, gap = 1.62, 0.95, 0.28
    fig, ax = plt.subplots(figsize=(12.4, 2.5))
    for i, (title, detail, fill) in enumerate(STEPS):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=INK if title == "Output" else fill,
                                    **(DASH if fill == LEARN else dict(ec="none"))))
        tc = PAPER if title == "Output" else INK
        ax.text(x + w / 2, h - 0.2, title, ha="center", va="center", fontsize=10, fontweight=600, color=tc)
        ax.text(x + w / 2, 0.33, detail, ha="center", va="center", fontsize=8.6, linespacing=1.3,
                color=PAPER if title == "Output" else MUTED)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.04, h / 2), (x - 0.04, h / 2),
                                         arrowstyle="-|>,head_length=4,head_width=2.5", color=MUTED, lw=1.1))
    # Bracket over the two learned steps: what they are fitted on.
    x0, x1 = 3 * (w + gap), 4 * (w + gap) + w
    ax.plot([x0, x0, x1, x1], [h + 0.08, h + 0.16, h + 0.16, h + 0.08], color=MUTED, lw=1)
    ax.text((x0 + x1) / 2, h + 0.24, "Closure targets and twin slopes from DIII-D EFIT", ha="center", va="bottom",
            fontsize=8.8, color=INK)
    for k, (lab, fill) in enumerate((("physics model", PHYS), ("learned, without MAST labels", LEARN))):
        lx = k * 1.9
        ax.add_patch(FancyBboxPatch((lx, -0.36), 0.16, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=fill, **(DASH if fill == LEARN else dict(ec="none"))))
        ax.text(lx + 0.24, -0.28, lab, va="center", fontsize=8.6, color=MUTED)
    ax.set_xlim(-0.05, 7 * w + 6 * gap + 0.05)
    ax.set_ylim(-0.45, h + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"pipeline.{ext}", facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    main()
