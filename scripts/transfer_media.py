"""Compose the Blender renders into the website MP4, GitHub GIF and social poster.

Usage: python scripts/transfer_media.py /path/to/frames
Requires Pillow and ffmpeg.
"""
import argparse
import json
import subprocess
from functools import lru_cache, partial
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from transfer_frames import discharges
from transfer_sections import sections

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/figures"
FONT = ROOT / "scripts/fonts"
INK, MUTED, RULE = "#1c2934", "#4e606d", "#c5cfd4"
VIOLET, BLUE = "#9a315a", "#225c91"
SIZE = (1500, 940)


@lru_cache(maxsize=32)
def font(size, bold):
    weight = "SemiBold" if bold else "Regular"
    return ImageFont.truetype(str(FONT/f"IBMPlexSans-{weight}.ttf"), size)


def text(draw, x, y, value, size, color=INK, bold=False, anchor="la"):
    draw.text((x,y), value, fill=color, font=font(size,bold), anchor=anchor)


def plate(render, source, index):
    im = Image.new("RGB", SIZE, "white")
    with Image.open(render) as cut:
        im.paste(cut, (0, 105), cut.getchannel("A"))
    draw = ImageDraw.Draw(im)

    label = partial(text, draw)
    label(55,24,"TwinEq",32,bold=True)
    label(177,32,"2026 Fusion Equilibrium Challenge  ·  Joint third in Track 2",22,MUTED)
    label(1445,32,"Anas Elghoudane  ·  Université de Montréal",22,MUTED,anchor="ra")
    draw.line((55,78,1445,78), fill=RULE, width=2)
    label(55,94,"Reconstructing tokamak plasma shapes",45,bold=True)
    label(55,151,"A tokamak uses magnetic fields to confine hot, ionized gas for fusion research.",21,MUTED)
    x = 763
    label(x,337,"Learned on DIII-D",24,bold=True,anchor="ma")
    draw.line((x-83,392,x+80,392), fill=INK,width=4)
    draw.polygon([(x+83,392),(x+64,382),(x+64,402)], fill=INK)
    label(x,415,"Current distribution",20,MUTED,anchor="ma")
    label(x,445,"and the strength",20,MUTED,anchor="ma")
    label(x,475,"of each correction",20,MUTED,anchor="ma")
    label(370,699,"DIII-D",39,BLUE,True,"ma")
    label(370,749,"Conventional tokamak  ·  San Diego, California, United States",25,anchor="ma")
    label(370,788,f"Reconstructed from measurements  ·  {source[index]['time_ms']/1000:.2f} seconds",22,MUTED,anchor="ma")
    label(1147,699,"MAST",39,VIOLET,True,"ma")
    label(1147,749,"Spherical tokamak  ·  Culham, Oxfordshire, United Kingdom",25,anchor="ma")
    position = index / 2
    label(1147,788,f"Predicted from sensor data  ·  {65 + 5*position:g} milliseconds",22,MUTED,anchor="ma")
    draw.line((55,847,1445,847),fill=RULE,width=2)
    label(55,874,"1 metre",22,MUTED)
    start = 155
    end = start + round(1500/14.5)
    draw.line((start,892,end,892),fill=INK,width=3)
    for pos in (start,end):
        draw.line((pos,885,pos,899),fill=INK,width=3)
    label(285,874,"Common spatial scale",22,MUTED)
    label(1445,874,"Moving highlights illustrate toroidal rotation.",22,MUTED,anchor="ra")
    return im


def encode(stem, image, count, poster_only):
    path = FIG / stem
    image(count//2).save(path.with_suffix(".png"), optimize=True)
    if poster_only:
        return
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
           "-video_size","1500x940","-framerate","12","-i","-","-vf","fps=24","-an","-c:v","libx264",
           "-pix_fmt","yuv420p","-crf","17","-movflags","+faststart",str(path.with_suffix(".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(count):
            proc.stdin.write(image(i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("MP4 encoding failed")
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(path.with_suffix(".mp4")),
                    "-filter_complex","fps=12,scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer",
                    "-loop","0",str(path.with_suffix(".gif"))],check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--poster-only", action="store_true")
    parser.add_argument("--figure", choices=("both", "transfer", "sections"), default="both")
    args = parser.parse_args()
    source, target = discharges()
    if args.figure in ("both", "transfer"):
        def hero(i):
            return plate(args.folder/f"machine-{i:03}.png", source, i)
        encode("twineq-transfer", hero, len(source), args.poster_only)
    if args.figure in ("both", "sections"):
        machines = json.loads((FIG/"machines3d.json").read_text())["machines"]
        def section(i):
            return sections(machines, source, target, i, SIZE, text)
        encode("twineq-sections", section, len(source), args.poster_only)


if __name__ == "__main__":
    main()
