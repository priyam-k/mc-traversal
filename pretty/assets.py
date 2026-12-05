"""Loads the game's own textures from the Minecraft install on this machine.

The textures are read straight out of the installed game's jar each time the
replay is rendered. Nothing is copied into this project, so the repository
does not contain or redistribute Mojang's files. Without an install the
renderer falls back to its own made-up textures.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

VERSIONS = Path.home() / "Library/Application Support/minecraft/versions"
BLOCKS = "assets/minecraft/textures/block/"
SKIN = "assets/minecraft/textures/entity/player/wide/steve.png"


def find_jar():
    """The most recently installed version that has the textures we need."""
    jars = sorted(VERSIONS.glob("*/*.jar"), key=lambda p: p.stat().st_mtime, reverse=True)
    for jar in jars:
        try:
            with zipfile.ZipFile(jar) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            continue
        if {BLOCKS + "stone.png", BLOCKS + "diamond_block.png", BLOCKS + "lava_still.png", SKIN} <= names:
            return jar
    return None


def load(jar=None):
    """Returns {"stone", "diamond": 16x16x3 arrays, "lava": list of arrays,
    "lava_order": frame order, "lava_ticks": game ticks per frame,
    "skin": 64x64 RGBA image, "source": path}, or None if no install is found."""
    jar = Path(jar) if jar else find_jar()
    if jar is None or not jar.exists():
        return None
    with zipfile.ZipFile(jar) as z:
        def image(name, mode):
            return Image.open(io.BytesIO(z.read(name))).convert(mode)

        strip = np.asarray(image(BLOCKS + "lava_still.png", "RGB"))
        lava = [strip[i:i + 16] for i in range(0, strip.shape[0], 16)]
        order, ticks = list(range(len(lava))), 2
        try:
            animation = json.loads(z.read(BLOCKS + "lava_still.png.mcmeta"))["animation"]
            ticks = int(animation.get("frametime", 1))
            order = [f if isinstance(f, int) else f["index"] for f in animation.get("frames", order)]
        except (KeyError, ValueError):
            pass
        return {
            "stone": np.asarray(image(BLOCKS + "stone.png", "RGB")),
            "diamond": np.asarray(image(BLOCKS + "diamond_block.png", "RGB")),
            "lava": lava, "lava_order": order, "lava_ticks": ticks,
            "skin": image(SKIN, "RGBA"), "source": jar,
        }
