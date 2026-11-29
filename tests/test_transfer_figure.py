import json
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

DOCS = Path(__file__).resolve().parents[1] / "docs"


class ReplayMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.videos = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "video":
            self.current = attrs
            self.videos[attrs["id"]] = attrs
        elif tag == "source" and self.current is not None:
            self.current["source"] = attrs["src"]

    def handle_endtag(self, tag):
        if tag == "video":
            self.current = None


def test_website_and_readme_ship_both_views_of_the_whole_discharge():
    page = ReplayMarkup()
    page.feed((DOCS / "index.html").read_text())
    figures = DOCS / "figures"
    source = json.loads((figures / "diiid_replay.json").read_text())["frames"]
    target = json.loads((figures / "shot_replay.json").read_text())["frames"]
    assert all(a["time_ms"] < b["time_ms"] for a, b in pairwise(source))
    for view, stem in [("transfer-replay", "twineq-transfer"), ("sections-replay", "twineq-sections")]:
        attrs = page.videos[view]
        assert {"controls", "loop", "muted", "playsinline"} <= attrs.keys()
        assert (DOCS / attrs["source"]) == figures / f"{stem}.mp4"
        assert (DOCS / attrs["source"]).is_file()
        gif = figures / f"{stem}.gif"
        assert str(gif.relative_to(DOCS.parent)) in (DOCS.parent / "README.md").read_text()
        with Image.open(gif) as animation, Image.open(DOCS / attrs["poster"]) as poster:
            assert animation.n_frames == len(source) == 2*len(target)-1
            assert animation.info["loop"] == 0
            assert poster.size == (int(attrs["width"]), int(attrs["height"]))


def test_both_plasmas_move_in_the_exported_gif():
    # Crop the plasma inside each cutaway so changing labels cannot satisfy this test.
    regions = [(145, 230, 395, 360), (696, 230, 843, 345)]
    with Image.open(DOCS / "figures/twineq-transfer.gif") as animation:
        for box in regions:
            snapshots = []
            for i in range(0, animation.n_frames, 9):
                animation.seek(i)
                snapshots.append(np.asarray(animation.convert("RGB").crop(box), dtype="int16"))
            change = np.abs(np.diff(snapshots, axis=0)).max(axis=3)
            assert np.median((change > 22).mean(axis=(1, 2))) > 0.09
