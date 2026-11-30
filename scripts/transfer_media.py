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
INK, MUTED, RULE = "#18242e", "#3b4c59", "#c5cfd4"
SUBTLE = "#485966"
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
        im.paste(cut, (0, 118), cut.getchannel("A"))
    draw = ImageDraw.Draw(im)

    label = partial(text, draw)
    label(55,28,"NeurIPS 2026 Fusion Equilibrium Challenge",25,bold=True)
    label(595,30,"·  Joint 3rd in Challenge 2 (G = 0.864)",22,MUTED)
    label(1445,30,"Anas Elghoudane  ·  Université de Montréal",22,MUTED,anchor="ra")
    draw.line((55,78,1445,78), fill=RULE, width=2)
    label(55,94,"Reconstructing plasma shapes without magnetic sensors",42,bold=True)
    label(55,149,"Tokamaks confine plasma magnetically; our model infers its shape from coils & lasers alone.",20,MUTED)
    x = 782
    label(x,332,"Zero-shot transfer",24,bold=True,anchor="ma")
    draw.line((x-83,388,x+80,388), fill=INK,width=4)
    draw.polygon([(x+83,388),(x+64,378),(x+64,398)], fill=INK)
    label(x,410,"Grad-Shafranov PDE",19,MUTED,anchor="ma")
    label(x,440,"+ GBDT & Ridge ML",19,MUTED,anchor="ma")
    label(x,470,"0 MAST labels",19,MUTED,anchor="ma")
    label(370,699,"DIII-D",39,BLUE,True,"ma")
    label(370,749,"Training tokamak  ·  San Diego, United States",24,anchor="ma")
    label(370,788,f"Reference magnetic shape  ·  {source[index]['time_ms']/1000:.2f} s",21,MUTED,anchor="ma")
    label(1147,699,"MAST",39,VIOLET,True,"ma")
    label(1147,749,"Unseen spherical tokamak  ·  Culham, United Kingdom",24,anchor="ma")
    position = index / 2
    label(1147,788,f"Predicted from coils & laser only  ·  {65 + 5*position:g} ms",21,MUTED,anchor="ma")
    draw.line((55,847,1445,847),fill=RULE,width=2)
    label(55,876,"1 m",20,SUBTLE)
    start = 104
    end = start + round(1500/15.4)
    draw.line((start,892,end,892),fill=MUTED,width=3)
    for pos in (start,end):
        draw.line((pos,886,pos,898),fill=MUTED,width=3)
    label(218,876,"Common scale",20,SUBTLE)
    draw.line((378,892,410,892), fill="#14a86b", width=4)
    label(422,876,"Thomson laser",20,SUBTLE)
    label(1445,876,"Physics + ML  ·  0 MAST labels  ·  CPU only (M4)",20,SUBTLE,anchor="ra")
    return im


def encode(stem, image, count, poster_only):
    path = FIG / stem
    image(count//2).save(path.with_suffix(".png"), optimize=True)
    if poster_only:
        return
    # Smooth 24 fps MP4 at the exact 12 fps discharge pace (~9.5 s): blend adjacent
    # frames at half-steps so plasma motion is fluid without speeding up playback.
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
           "-video_size","1500x940","-framerate","24","-i","-","-an","-c:v","libx264",
           "-pix_fmt","yuv420p","-crf","17","-movflags","+faststart",str(path.with_suffix(".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        prev = image(0)
        proc.stdin.write(prev.tobytes())
        for i in range(1, count):
            cur = image(i)
            proc.stdin.write(Image.blend(prev, cur, 0.5).tobytes())
            proc.stdin.write(cur.tobytes())
            prev = cur
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("MP4 encoding failed")
    # GIF keeps the exact 115 source frames at 12 fps (matching unit tests and 9.58 s pace).
    gif_cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(path.with_suffix(".mp4")),
               "-filter_complex","select='not(mod(n,2))',setpts=N/12/TB,scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff:max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
               "-fps_mode","passthrough","-loop","0",str(path.with_suffix(".gif"))]
    subprocess.run(gif_cmd, check=True)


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
