"""Isometric renderer for MinecraftEnv replays.

Draws the block world from a fixed isometric camera with pixel-art textures,
and the player as a blocky figure whose legs and arms swing with movement and
whose head turns separately from the body. When Minecraft is installed on
this machine the block textures and the player skin are read from the game
itself (see assets.py); otherwise made-up look-alikes generated here are used.

Camera: looks from the +x, +z, +y corner. A world point lands on screen at
    sx = ox + (x - z) * hw
    sy = oy + (x + z) * hh - y * hv
so +x runs down-right, +z runs down-left and +y runs up.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from env.mc_env import AIR, DIAMOND, EYE_HEIGHT, LAVA, SNEAK_EYE_HEIGHT, STONE

SKY_TOP, SKY_BOTTOM = (112, 164, 252), (198, 224, 255)
FACING_LINE = (40, 70, 255)                 # the blue line of the game's hitbox view
# Waypoint rings: colour, and radius as a share of half a block's width on screen
MARKERS = {"done": ((96, 220, 120), 0.26), "current": ((255, 225, 60), 0.44),
           "next": ((90, 200, 255), 0.34), "later": ((225, 225, 235), 0.22)}
MARKER_EDGE = (24, 28, 40)
LAVA_FRAMES = 4
TILE_WIDTHS = (48, 40, 32, 24, 16, 8)       # half-widths of a block on screen, largest first
TOP, SIDE_X, SIDE_Z = 1.0, 0.80, 0.62       # brightness of the three visible faces
HEIGHT_GLOW = 0.07                          # extra brightness per block of height
SHADOW_ALPHA = 105                          # darkness of the shadow under floating blocks (0-255)


# ------------------------------------------------------------------ textures

def _stone(rng):
    shade = 126 + rng.integers(-7, 8, (16, 16))
    for _ in range(9):                                      # darker and lighter patches
        x, y = rng.integers(0, 15), rng.integers(0, 15)
        w, h = rng.integers(2, 6), rng.integers(1, 3)
        shade[y:y + h, x:x + w] += rng.choice([-20, -14, 12])
    return np.repeat(shade[:, :, None], 3, axis=2)


def _diamond(rng):
    tex = np.empty((16, 16, 3), dtype=np.int64)
    tex[:] = (99, 219, 213)
    tex += rng.integers(-8, 9, (16, 16, 1))
    for _ in range(7):                                      # facets
        x, y, n = rng.integers(2, 12), rng.integers(2, 12), rng.integers(2, 4)
        colour = (214, 250, 246) if rng.random() < 0.5 else (58, 176, 172)
        for i in range(n):
            tex[min(y + i, 13), min(x + i, 13)] = colour
    tex[0, :], tex[:, 0] = (216, 252, 248), (216, 252, 248)   # light top and left edge
    tex[15, :], tex[:, 15] = (30, 128, 132), (30, 128, 132)   # dark bottom and right edge
    return tex


def _lava(rng, frame):
    phase = 2 * math.pi * frame / LAVA_FRAMES
    yy, xx = np.mgrid[0:16, 0:16]
    glow = (np.sin(xx * 0.8 + phase) + np.sin(yy * 0.65 - phase)
            + np.sin((xx + yy) * 0.45 + 2 * phase)) / 3.0     # -1 to 1
    glow = np.clip(glow * 0.5 + 0.5 + rng.normal(0, 0.05, (16, 16)), 0, 1)[:, :, None]
    dark, bright = np.array((196, 58, 8)), np.array((255, 198, 48))
    return dark + (bright - dark) * glow ** 1.6


def make_textures(seed=7):
    """The made-up textures, used when the game's own are not available."""
    rng = np.random.default_rng(seed)
    textures = {STONE: [_stone(rng)], DIAMOND: [_diamond(rng)],
                LAVA: [_lava(np.random.default_rng(seed + 2), f) for f in range(LAVA_FRAMES)]}
    return {block: [np.clip(t, 0, 255).astype(np.uint8) for t in frames]
            for block, frames in textures.items()}


# ------------------------------------------------------------- block sprites

def _affine(dest, src):
    """Coefficients for PIL's AFFINE transform: maps three destination points
    back to three source points."""
    a = np.array([[x, y, 1.0] for x, y in dest])
    cx = np.linalg.solve(a, np.array([p[0] for p in src], dtype=float))
    cy = np.linalg.solve(a, np.array([p[1] for p in src], dtype=float))
    return (*cx, *cy)


def make_sprite(texture, hw, hh, hv):
    """One block drawn as its three visible faces, with a transparent
    background. Local point (x, y, z) in the unit cube sits at
    (hw + (x - z) * hw, 1 + (x + z) * hh + (1 - y) * hv). The extra row at
    the top lets the top face overlap the block behind by one pixel, which
    hides the seams between neighbours."""
    size = (2 * hw, 2 * hh + hv + 1)
    sprite = Image.new("RGBA", size, (0, 0, 0, 0))
    top = [(hw, 0), (2 * hw, hh), (hw, 2 * hh), (0, hh)]
    faces = [
        # corners of the texture's (0,0), (16,0), (16,16), (0,16) on screen, brightness, rows moved down
        ([(0, hh), (hw, 2 * hh), (hw, 2 * hh + hv), (0, hh + hv)], SIDE_Z, 1),             # +z side
        ([(hw, 2 * hh), (2 * hw, hh), (2 * hw, hh + hv), (hw, 2 * hh + hv)], SIDE_X, 1),   # +x side
        (top, TOP, 0),
        (top, TOP, 1),
    ]
    for quad, brightness, down in faces:
        quad = [(x, y + down) for x, y in quad]
        shaded = Image.fromarray((texture * brightness).astype(np.uint8), "RGB")
        coeffs = _affine([quad[0], quad[1], quad[3]], [(0, 0), (16, 0), (0, 16)])
        face = shaded.transform(size, Image.AFFINE, coeffs, resample=Image.NEAREST)
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).polygon(quad, fill=255, outline=255)
        sprite.paste(face, (0, 0), mask)
    return sprite


# ------------------------------------------------------------------ renderer

class IsoRenderer:
    def __init__(self, size=(960, 640), assets=None):
        """assets: what pretty.assets.load() returned (the game's textures),
        or None to use the made-up ones."""
        self.size = size
        self.skin = None
        if assets:
            self.textures = {STONE: [assets["stone"]], DIAMOND: [assets["diamond"]], LAVA: assets["lava"]}
            self.lava_order, self.lava_ticks = assets["lava_order"], assets["lava_ticks"]
            self.skin = assets["skin"]
        else:
            self.textures = make_textures()
            self.lava_order, self.lava_ticks = list(range(LAVA_FRAMES)), 6
        self._sprites = {}
        self.font = ImageFont.load_default(size=15)
        self._make_sky()
        self.fit([(0, 0, 0), (1, 1, 1)])

    # -- camera

    def _make_sky(self):
        w, h = self.size
        sky = np.linspace(0, 1, h)[:, None, None]
        gradient = np.array(SKY_TOP) + (np.array(SKY_BOTTOM) - np.array(SKY_TOP)) * sky
        self._sky = Image.fromarray(np.broadcast_to(gradient, (h, w, 3)).astype(np.uint8))

    def fit_canvas(self, points, hw, pad):
        """For a camera that follows the player: fix the zoom (hw = half the
        width of a block on screen) and make the picture big enough to hold
        every (x, y, z) point plus `pad` = (x, y) pixels of sky on each side.
        frame() then cuts a window out of this big picture."""
        pts = np.asarray(points, dtype=float)
        self.hw, self.hh, self.hv = hw, hw // 2, hw * 9 // 8
        u = (pts[:, 0] - pts[:, 2]) * self.hw
        v = (pts[:, 0] + pts[:, 2]) * self.hh - pts[:, 1] * self.hv
        self.size = (int(u.max() - u.min()) + 2 * pad[0], int(v.max() - v.min()) + 2 * pad[1])
        self.ox, self.oy = round(pad[0] - u.min()), round(pad[1] - v.min())
        self.cam = np.array([1.0, self.hw / self.hv, 1.0])
        self._make_sky()

    def fit(self, points, margin=40):
        """Choose the largest zoom at which every (x, y, z) point is on
        screen, and centre the view on them."""
        pts = np.asarray(points, dtype=float)
        u = pts[:, 0] - pts[:, 2]
        for hw in TILE_WIDTHS:
            hh, hv = hw // 2, hw * 9 // 8
            v = (pts[:, 0] + pts[:, 2]) * hh - pts[:, 1] * hv
            wide, tall = (u.max() - u.min()) * hw, v.max() - v.min()
            if wide <= self.size[0] - 2 * margin and tall <= self.size[1] - 2 * margin:
                break
        self.hw, self.hh, self.hv = hw, hh, hv
        self.ox = round(self.size[0] / 2 - (u.max() + u.min()) / 2 * hw)
        self.oy = round(self.size[1] / 2 - (v.max() + v.min()) / 2)
        self.cam = np.array([1.0, hw / hv, 1.0])            # direction toward the camera

    def project(self, x, y, z):
        return (self.ox + (x - z) * self.hw, self.oy + (x + z) * self.hh - y * self.hv)

    def depth(self, x, y, z):
        """Larger is nearer the camera."""
        return x + z + y * self.cam[1]

    def lava_frame(self, tick):
        """Which lava picture to show on a given game tick."""
        return self.lava_order[(tick // self.lava_ticks) % len(self.lava_order)]

    def _sprite(self, block, lava_frame, level=0):
        """level: the block's height; higher blocks are drawn a little
        brighter, which helps the eye read height in this flat projection."""
        frames = self.textures[block]
        index = lava_frame % len(frames)
        key = (block, index, self.hw, level)
        if key not in self._sprites:
            lit = np.clip(frames[index].astype(float) * (1.0 + HEIGHT_GLOW * level), 0, 255)
            self._sprites[key] = make_sprite(lit, self.hw, self.hh, self.hv)
        return self._sprites[key]

    def _shade(self):
        """A dark see-through diamond the size of a block's top face: the
        shadow that a block higher up casts straight down."""
        key = ("shade", self.hw)
        if key not in self._sprites:
            hw, hh = self.hw, self.hh
            shade = Image.new("RGBA", (2 * hw, 2 * hh + 1), (0, 0, 0, 0))
            ImageDraw.Draw(shade).polygon([(hw, 0), (2 * hw, hh), (hw, 2 * hh), (0, hh)],
                                          fill=(0, 0, 0, SHADOW_ALPHA))
            self._sprites[key] = shade
        return self._sprites[key]

    def _paste_block(self, image, bx, by, bz, block, lava_frame, blocks=None):
        x, y = self.project(bx, by + 1, bz)
        x -= self.hw
        y -= 1
        if x > self.size[0] or y > self.size[1] or x + 2 * self.hw < 0 or y + 2 * self.hh + self.hv < 0:
            return
        sprite = self._sprite(block, lava_frame, by if block != LAVA else 0)
        image.paste(sprite, (int(x), int(y)), sprite)
        # Open air above this block with something floating higher up: shadow on its top
        if blocks is not None and by + 2 < blocks.shape[1] and not blocks[bx, by + 1, bz] \
                and blocks[bx, by + 2:, bz].any():
            shade = self._shade()
            image.paste(shade, (int(x), int(y) + 1), shade)

    # -- world

    def background(self, blocks, lava_frame=0):
        """The sky and every block, drawn far to near."""
        image = self._sky.copy()
        xs, ys, zs = np.nonzero(blocks)
        order = np.lexsort((ys, xs + zs + ys))              # by depth, then height
        for i in order:
            x, y, z = int(xs[i]), int(ys[i]), int(zs[i])
            if self._hidden(blocks, x, y, z):
                continue
            self._paste_block(image, x, y, z, int(blocks[x, y, z]), lava_frame, blocks)
        return image

    @staticmethod
    def _hidden(blocks, x, y, z):
        """A block with a block above it, in front in x and in front in z has
        no visible face."""
        X, Y, Z = blocks.shape
        return (y + 1 < Y and x + 1 < X and z + 1 < Z
                and blocks[x, y + 1, z] and blocks[x + 1, y, z] and blocks[x, y, z + 1])

    def _paste_face(self, image, poly, box, brightness):
        """Draw one rectangle of the skin onto a four-cornered face.
        poly: screen corners for the rectangle's top-left, top-right,
        bottom-right, bottom-left."""
        u, v, w, h = box
        x0, y0 = math.floor(min(p[0] for p in poly)), math.floor(min(p[1] for p in poly))
        x1, y1 = math.ceil(max(p[0] for p in poly)) + 1, math.ceil(max(p[1] for p in poly)) + 1
        local = [(px - x0, py - y0) for px, py in poly]
        try:
            coeffs = _affine([local[0], local[1], local[3]], [(u, v), (u + w, v), (u, v + h)])
        except np.linalg.LinAlgError:
            return                                          # face is edge-on
        size = (x1 - x0, y1 - y0)
        patch = self.skin.transform(size, Image.AFFINE, coeffs, resample=Image.NEAREST)
        red, green, blue, alpha = patch.split()
        patch = Image.merge("RGB", [c.point(lambda value: int(value * brightness)) for c in (red, green, blue)])
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).polygon(local, fill=255, outline=255)
        image.paste(patch, (x0, y0), ImageChops.multiply(mask, alpha))

    # -- one frame

    def frame(self, background, blocks, players, lava_frame=0, labels=(), view=None, markers=()):
        """Draw the players and overlays onto a copy of the background.
        players: list of (state, pose, opacity). state is a dict with pos,
        yaw, pitch; pose comes from Animator.pose(); opacity is 0 to 1, and
        anything below 1 is drawn see-through, as a ghost.
        view: (left, top, width, height) to draw only that window of the
        background (used by the following camera).
        markers: waypoints to mark on the ground, as ((x, y, z), style) with
        style one of "done", "current", "next", "later"."""
        if view is None:
            return self._frame(background.copy(), blocks, players, lava_frame, labels, markers)
        left, top, width, height = view
        saved = (self.ox, self.oy, self.size)
        self.ox, self.oy, self.size = self.ox - left, self.oy - top, (width, height)
        try:
            window = background.crop((left, top, left + width, top + height))
            return self._frame(window, blocks, players, lava_frame, labels, markers)
        finally:
            self.ox, self.oy, self.size = saved

    def _draw_markers(self, image, blocks, markers):
        """Waypoints as flat rings lying on the ground. They are drawn over the
        world and under the players, and show through blocks in front of them."""
        draw = ImageDraw.Draw(image)
        line = max(2, self.hw // 12)
        for (x, y, z), style in markers:
            cell = (math.floor(x), math.floor(y), math.floor(z))
            inside = all(0 <= c < n for c, n in zip(cell, blocks.shape)) and blocks[cell] != AIR
            cx, cy = self.project(x, y + (1.02 if inside else 0.02), z)      # on top of a block that is in the way
            colour, size = MARKERS[style]
            r = self.hw * size

            def ring(radius, fill, width):
                draw.ellipse([cx - radius, cy - radius / 2, cx + radius, cy + radius / 2], outline=fill, width=width)

            if style == "done":
                draw.ellipse([cx - r, cy - r / 2, cx + r, cy + r / 2], fill=colour, outline=MARKER_EDGE)
                continue
            ring(r + 1, MARKER_EDGE, line + 2)                                # dark edge, so it shows on any block
            ring(r, colour, line)
            if style == "current":
                d = r * 0.3
                draw.ellipse([cx - d, cy - d / 2, cx + d, cy + d / 2], fill=colour, outline=MARKER_EDGE)

    def _frame(self, image, blocks, players, lava_frame, labels, markers=()):
        self._draw_markers(image, blocks, markers)

        # Far players first, so nearer ones are drawn over them
        for state, pose, opacity in sorted(players, key=lambda p: self.depth(*p[0]["pos"])):
            if opacity <= 0.01:
                continue
            if opacity >= 0.99:
                self._draw_player(image, blocks, state, pose, lava_frame)
            else:
                layer = image.copy()
                self._draw_player(layer, blocks, state, pose, lava_frame)
                image = Image.blend(image, layer, opacity)

        # Labels in the corner: (text, lit, colour)
        draw = ImageDraw.Draw(image)
        y = 12
        for text, lit, colour in labels:
            width = int(draw.textlength(text, font=self.font)) + 16
            fill = colour if lit else (24, 28, 40)
            draw.rounded_rectangle([12, y, 12 + width, y + 24], radius=5, fill=fill, outline=colour, width=2)
            draw.text((20, y + 3), text, fill=(24, 28, 40) if lit else colour, font=self.font)
            y += 30
        return image

    def _draw_player(self, image, blocks, state, pose, lava_frame):
        """Draw one player, its shadow and its facing line onto the image."""
        from .player import player_faces

        px, py, pz = state["pos"]

        # Soft shadow on whatever is below the player
        column = blocks[int(px) % blocks.shape[0], :, int(pz) % blocks.shape[2]]
        below = [y for y in range(min(int(math.floor(py + 1e-6)), blocks.shape[1]))[::-1] if column[y]]
        if below:
            cx, cy = self.project(px, below[0] + 1, pz)
            rx, ry = 0.42 * self.hw, 0.21 * self.hw
            shadow = Image.new("RGBA", (int(2 * rx) + 2, int(2 * ry) + 2), (0, 0, 0, 0))
            ImageDraw.Draw(shadow).ellipse([0, 0, 2 * rx, 2 * ry], fill=(0, 0, 0, 70))
            image.paste(shadow, (int(cx - rx), int(cy - ry)), shadow)

        # The player, and a mask of exactly the pixels it covers
        draw = ImageDraw.Draw(image)
        covered = Image.new("L", image.size, 0)
        cover = ImageDraw.Draw(covered)
        faces = player_faces(self, state, pose, skinned=self.skin is not None)
        xs = [p[0] for _, poly, _ in faces for p in poly]
        ys = [p[1] for _, poly, _ in faces for p in poly]
        for _, poly, paint in faces:
            cover.polygon(poly, fill=255, outline=255)
            if isinstance(paint[0], int):                     # a flat colour
                draw.polygon(poly, fill=paint, outline=paint)
            else:                                           # (texture box, brightness) from the skin
                self._paste_face(image, poly, *paint)

        # Blocks in front of the player hide it. Every block that is in front
        # and overlaps the player on screen is drawn again, far to near, on a
        # copy; the copy then replaces only the pixels the player covers, so
        # nothing else in the picture is disturbed.
        bx, by, bz = np.nonzero(blocks)
        half, tall = 0.3, 1.8
        block_in_front = (bx >= px + half) | (bz >= pz + half) | (by >= py + tall)
        player_in_front = (px - half >= bx + 1) | (pz - half >= bz + 1) | (py >= by + 1)
        sx = self.ox + (bx - bz) * self.hw
        sy = self.oy + (bx + bz) * self.hh - (by + 1) * self.hv
        overlaps = ((sx + self.hw >= min(xs)) & (sx - self.hw <= max(xs))
                    & (sy + 2 * self.hh + self.hv >= min(ys)) & (sy <= max(ys)))
        front = np.nonzero(block_in_front & ~player_in_front & overlaps)[0]
        if len(front):
            front = front[np.lexsort((by[front], (bx + by + bz)[front]))]
            redrawn = image.copy()
            for i in front:
                self._paste_block(redrawn, int(bx[i]), int(by[i]), int(bz[i]),
                                  int(blocks[bx[i], by[i], bz[i]]), lava_frame, blocks)
            image.paste(redrawn, (0, 0), covered)

        # Facing line from the eyes, two blocks long, always on top
        draw = ImageDraw.Draw(image)
        yaw, pitch = math.radians(state["yaw"]), math.radians(state["pitch"])
        look = (-math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch))
        eye = (px, py + (SNEAK_EYE_HEIGHT if state.get("sneaking") else EYE_HEIGHT), pz)
        tip = tuple(eye[i] + 2.0 * look[i] for i in range(3))
        draw.line([self.project(*eye), self.project(*tip)], fill=FACING_LINE, width=max(2, self.hw // 10))
