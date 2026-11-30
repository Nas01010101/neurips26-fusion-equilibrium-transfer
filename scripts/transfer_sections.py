"""Draw the paired poloidal sections using the same contours as the rotating plasma surfaces."""

import numpy as np
from PIL import Image, ImageDraw
from transfer_frames import mast_slice


def sections(machines, source, target, index, canvas, text):
    image = Image.new("RGB", canvas, "white")
    draw = ImageDraw.Draw(image)
    ink, grey, grid = "#18242e", "#3b4c59", "#dee4e7"
    blue, rose = "#225c91", "#9a315a"
    text(draw, 55, 28, "NeurIPS 2026 Fusion Equilibrium Challenge", 25, bold=True)
    text(draw, 595, 30, "·  Joint 3rd in Challenge 2 (G = 0.864)", 22, grey)
    text(draw, 1445, 30, "Anas Elghoudane  ·  Université de Montréal", 22, grey, anchor="ra")
    draw.line((55, 78, 1445, 78), fill=grid, width=2)
    text(draw, 55, 93, "Magnetic surfaces in vertical cross-section", 45, bold=True)
    text(draw, 55, 155, "Each contour traces a surface of equal magnetic flux inside the plasma.", 23, grey)

    scale, mid = 129, 527

    def panel(left, frame, machine, color, tint, subtitle):
        centre = left + 1.5*scale
        text(draw, centre, 198, machine["name"], 32, color, True, "ma")
        text(draw, centre, 241, subtitle, 21, grey, anchor="ma")

        def project(points):
            rz = np.asarray(points).reshape(-1, 2)
            return [(left+r*scale, mid-z*scale) for r,z in rz]

        bottom = mid + 2*scale
        for radius in range(4):
            x = left + radius*scale
            draw.line((x, mid-2*scale, x, bottom), fill=grid, width=1)
            text(draw, x, bottom+7, str(radius), 19, grey, anchor="ma")
        for height in range(-2, 3):
            y = mid - height*scale
            draw.line((left, y, left+3*scale, y), fill=grid, width=1)
            text(draw, left-12, y, str(height).replace("-", "−"), 19, grey, anchor="rm")
        draw.line((left, mid-2*scale, left, bottom, left+3*scale, bottom), fill=grey, width=2)
        for polygon in machine["coils"]:
            draw.polygon(project(polygon), fill="#e6e8ea", outline="#818d96", width=2)
        # The edge is the last ring. Fill towards the axis so all six levels remain visible.
        for k, ring in enumerate(reversed(frame["c"])):
            color_mix = np.asarray(tint)*(.13+.10*k) + 255*(.87-.10*k)
            draw.polygon(project(ring), fill=tuple(color_mix.round().astype(int)), outline=color, width=3 if k==0 else 2)
        [(x,y)] = project(frame["axis"])
        draw.ellipse((x-4,y-4,x+4,y+4), fill=ink)
        text(draw, centre, bottom+36, "Distance from machine axis (metres)", 21, grey, anchor="ma")

    panel(165, source[index], machines[0], blue, (62,137,209),
          f"Reconstruction  ·  {source[index]['time_ms']/1000:.2f} seconds")
    panel(952, mast_slice(target,index), machines[1], rose, (215,96,145),
          f"Zero-shot prediction  ·  {65+2.5*index:g} ms")

    # Rotate the shared axis title; the same fixed metre scale applies to both panels.
    label = Image.new("RGBA", (225, 35))
    text(ImageDraw.Draw(label), 0, 0, "Height (metres)", 22, grey)
    label = label.rotate(90,expand=True)
    image.paste(label, (67,mid-130), label)
    text(draw, 752, 461, "Model transfer", 25, ink, True, "ma")
    draw.line((674, 518, 822, 518), fill=ink, width=4)
    draw.polygon([(824,518),(805,507),(805,529)], fill=ink)
    draw.line((55,865,1445,865), fill=grid, width=2)
    draw.ellipse((65,899,75,909), fill=ink)
    text(draw, 88, 889, "Magnetic axis", 22, grey)
    draw.rectangle((292,897,309,910), outline="#818d96", fill="#e6e8ea", width=2)
    text(draw, 323, 889, "Field coils", 22, grey)
    text(draw, 1445, 889, "Same spatial scale  ·  Independent discharge times", 22, grey, anchor="ra")
    return image
