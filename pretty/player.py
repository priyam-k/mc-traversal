"""The player figure for the isometric renderer, and its animation.

The figure is built from boxes with the game's proportions: 32 "pixels" tall
(1.8 blocks), with an 8x8x8 head, an 8x12x4 body and 4x12x4 arms and legs.
It is textured with the game's default skin when that is available (read
from the local install, see assets.py), and with plain made-up colours
otherwise.

Animation follows how the game moves its player model:
  - Legs and arms swing as the player covers ground; the swing grows with
    speed. Each arm moves opposite to the leg on its side.
  - The head always points where the player is looking (yaw and pitch).
  - The body does not follow small head turns. While moving it turns toward
    the direction of travel, and it is dragged along whenever the head gets
    more than 75 degrees away from it (50 when standing still).
  - Sneaking uses the game's crouch: the body leans forward 0.5 radians from
    the neck, the shoulders drop 3.2 pixels and the head 4.2, the arms hang
    back 0.4 radians and the legs slide 4 pixels back.
"""

from __future__ import annotations

import math

import numpy as np

PX = 1.8 / 32                       # one model pixel, in blocks

SKIN, SKIN_SHADE = (224, 172, 126), (190, 138, 98)
HAIR = (74, 48, 30)
SHIRT, PANTS, SHOES = (124, 77, 214), (44, 58, 102), (58, 58, 64)
EYE_WHITE, EYE_PUPIL = (250, 250, 250), (52, 60, 150)
LIGHT = np.array([0.45, 1.0, 0.25]) / np.linalg.norm([0.45, 1.0, 0.25])

# Box corners, as (x, y, z) picks from (min, max), and the six faces
CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


class Animator:
    """Keeps the body direction and walk cycle from tick to tick."""

    def __init__(self, state):
        self.body_yaw = state["yaw"]
        self.phase = 0.0            # position in the walk cycle
        self.amount = 0.0           # 0 standing, 1 full swing
        self.crouch = 0.0           # 0 standing, 1 fully crouched
        self.last = state["pos"]

    def update(self, state):
        x, _, z = state["pos"]
        dx, dz = x - self.last[0], z - self.last[2]
        self.last = state["pos"]
        distance = math.hypot(dx, dz)

        self.amount += (min(distance * 4.0, 1.0) - self.amount) * 0.4
        self.phase += self.amount
        self.crouch += ((1.0 if state.get("sneaking") else 0.0) - self.crouch) * 0.5

        moving = distance > 0.02
        if moving:                                           # turn toward the direction of travel
            travel = math.degrees(math.atan2(-dx, dz))
            self.body_yaw += _wrap(travel - self.body_yaw) * 0.3
        limit = 75.0 if moving else 50.0
        offset = max(-limit, min(limit, _wrap(state["yaw"] - self.body_yaw)))
        self.body_yaw = _wrap(state["yaw"] - offset)         # the head drags the body past the limit

    def pose(self, state):
        swing = math.cos(self.phase * 0.6662)
        return {
            "body_yaw": self.body_yaw,
            "head_yaw": _wrap(state["yaw"] - self.body_yaw),
            "head_pitch": state["pitch"],
            "leg": 1.4 * swing * self.amount,                # radians; right leg +, left leg -
            "arm": 1.0 * swing * self.amount,                # right arm -, left arm +
            "crouch": self.crouch,
        }


def _rotate_x(points, angle, pivot_y, pivot_z=0.0):
    """Swing points forward/back around a left-right axis through the pivot."""
    c, s = math.cos(angle), math.sin(angle)
    y, z = points[:, 1] - pivot_y, points[:, 2] - pivot_z
    out = points.copy()
    out[:, 1] = pivot_y + y * c - z * s
    out[:, 2] = pivot_z + y * s + z * c
    return out


def _rotate_y(points, angle):
    """Turn points around the vertical axis (positive turns to the right)."""
    c, s = math.cos(angle), math.sin(angle)
    out = points.copy()
    out[:, 0] = points[:, 0] * c - points[:, 2] * s
    out[:, 2] = points[:, 0] * s + points[:, 2] * c
    return out


def _shift(points, dy=0.0, dz=0.0):
    out = points.copy()
    out[:, 1] += dy
    out[:, 2] += dz
    return out


def _part_moves(pose):
    """How each body part is moved from the standing figure into this pose:
    a function per part that takes corner points and returns the moved ones."""
    leg, arm, crouch = pose["leg"], pose["arm"], pose.get("crouch", 0.0)
    head_yaw, head_pitch = math.radians(pose["head_yaw"]), math.radians(pose["head_pitch"])
    drop = 3.2 * crouch * PX            # shoulders and body come down
    back = 4.0 * crouch * PX            # legs slide back under the leaning body

    def leg_move(angle):
        return lambda pts: _rotate_x(_shift(pts, dz=-back), angle, 12 * PX, -back)

    def arm_move(angle):
        return lambda pts: _rotate_x(_shift(pts, dy=-drop), angle + 0.4 * crouch, 22 * PX - drop)

    return {
        "leg_r": leg_move(leg), "leg_l": leg_move(-leg),
        "arm_r": arm_move(-arm), "arm_l": arm_move(arm),
        "body": lambda pts: _rotate_x(_shift(pts, dy=-drop), 0.5 * crouch, 24 * PX - drop),
        "head": lambda pts: _shift(_rotate_y(_rotate_x(pts, head_pitch, 24 * PX), head_yaw),
                                   dy=-4.2 * crouch * PX),
    }


def _boxes(pose):
    """Every box of the figure as (part, layer, colour, corner points), in the
    figure's own frame: x to its left, y up, z forward, feet at the origin.
    Sizes are in model pixels."""
    moves = _part_moves(pose)
    spec = [
        # part, layer, colour, (x0, x1), (y0, y1), (z0, z1)
        ("leg_r", 0, PANTS, (-4, 0), (2.5, 12), (-2, 2)),
        ("leg_r", 0, SHOES, (-4, 0), (0, 2.5), (-2, 2)),
        ("leg_l", 0, PANTS, (0, 4), (2.5, 12), (-2, 2)),
        ("leg_l", 0, SHOES, (0, 4), (0, 2.5), (-2, 2)),
        ("body", 0, SHIRT, (-4, 4), (12, 24), (-2, 2)),
        ("arm_r", 0, SHIRT, (-8, -4), (20, 24), (-2, 2)),
        ("arm_r", 0, SKIN, (-8, -4), (12, 20), (-2, 2)),
        ("arm_l", 0, SHIRT, (4, 8), (20, 24), (-2, 2)),
        ("arm_l", 0, SKIN, (4, 8), (12, 20), (-2, 2)),
        ("head", 0, SKIN, (-4, 4), (24, 32), (-4, 4)),
        ("head", 1, HAIR, (-4.2, 4.2), (29.6, 32.3), (-4.2, 4.2)),          # top of the hair
        ("head", 1, HAIR, (-4.2, 4.2), (25.5, 29.6), (-4.2, -2.6)),         # back of the hair
        ("head", 2, EYE_WHITE, (-3, -1), (27, 28.2), (4, 4.08)),
        ("head", 2, EYE_WHITE, (1, 3), (27, 28.2), (4, 4.08)),
        ("head", 3, EYE_PUPIL, (-2, -1), (27, 28.2), (4.08, 4.14)),
        ("head", 3, EYE_PUPIL, (1, 2), (27, 28.2), (4.08, 4.14)),
        ("head", 2, SKIN_SHADE, (-1.2, 1.2), (25.3, 26.0), (4, 4.08)),      # mouth
    ]
    boxes = []
    for part, layer, colour, xs, ys, zs in spec:
        pts = np.array([[xs[i], ys[j], zs[k]] for i, j, k in CORNERS], dtype=float) * PX
        boxes.append((part, layer, colour, moves[part](pts)))
    return boxes


# The same figure, textured from a 64x64 player skin. Each box:
# part, (u, v) of its block in the skin, (x0, y0, z0) corner, (w, h, d) size
SKIN_PARTS = [
    ("leg_r", (0, 16), (-4, 0, -2), (4, 12, 4)),
    ("leg_l", (16, 48), (0, 0, -2), (4, 12, 4)),
    ("body", (16, 16), (-4, 12, -2), (8, 12, 4)),
    ("arm_r", (40, 16), (-8, 12, -2), (4, 12, 4)),
    ("arm_l", (32, 48), (4, 12, -2), (4, 12, 4)),
    ("head", (0, 0), (-4, 24, -4), (8, 8, 8)),
]


def _skin_faces(pose):
    """Every face of the skinned figure as (part, rectangle in the skin,
    four corners in the figure's frame). The corners go top-left, top-right,
    bottom-right, bottom-left of the skin rectangle."""
    moves = _part_moves(pose)
    faces = []
    for part, (u, v), (x0, y0, z0), (w, h, d) in SKIN_PARTS:
        x1, y1, z1 = x0 + w, y0 + h, z0 + d
        sides = [
            # skin rectangle, then the corners its top-left, top-right and bottom-left map to
            ((u + d, v + d, w, h), (x0, y1, z1), (x1, y1, z1), (x0, y0, z1)),              # front
            ((u + 2 * d + w, v + d, w, h), (x1, y1, z0), (x0, y1, z0), (x1, y0, z0)),      # back
            ((u, v + d, d, h), (x0, y1, z0), (x0, y1, z1), (x0, y0, z0)),                  # its right side
            ((u + d + w, v + d, d, h), (x1, y1, z1), (x1, y1, z0), (x1, y0, z1)),          # its left side
            ((u + d, v, w, d), (x0, y1, z0), (x1, y1, z0), (x0, y1, z1)),                  # top
            ((u + d + w, v, w, d), (x0, y0, z1), (x1, y0, z1), (x0, y0, z0)),              # bottom
        ]
        for box, p00, p10, p01 in sides:
            p00, p10, p01 = (np.array(p, dtype=float) for p in (p00, p10, p01))
            corners = np.array([p00, p10, p10 + p01 - p00, p01]) * PX
            faces.append((part, box, moves[part](corners)))
    return faces


def player_faces(renderer, state, pose, skinned=False):
    """The figure as flat four-cornered faces ready to draw, far to near:
    a list of (sort key, screen points, paint). Paint is a colour, or
    (rectangle in the skin, brightness) when skinned."""
    yaw = math.radians(pose["body_yaw"])
    forward = np.array([-math.sin(yaw), 0.0, math.cos(yaw)])
    left = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    origin = np.array(state["pos"], dtype=float)

    def to_world(pts):
        return origin + pts[:, [0]] * left + pts[:, [1]] * up + pts[:, [2]] * forward

    if skinned:
        quads = [(part, 0, box, to_world(pts)) for part, box, pts in _skin_faces(pose)]
    else:
        quads = [(part, layer, colour, to_world(pts)[list(face)])
                 for part, layer, colour, pts in _boxes(pose) for face in FACES]

    centres = {}
    for part, layer, _, corners in quads:                    # one depth per body part
        if layer == 0:
            centres.setdefault(part, []).append(corners.mean(axis=0))
    centres = {part: np.mean(points, axis=0) for part, points in centres.items()}

    faces = []
    for part, layer, paint, corners in quads:
        centre = corners.mean(axis=0)
        normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
        if np.dot(normal, centre - centres[part]) < 0:
            normal = -normal                                 # make it point out of the body part
        length = np.linalg.norm(normal)
        if length == 0 or np.dot(normal, renderer.cam) <= 0:
            continue                                         # facing away from the camera
        shade = 0.55 + 0.45 * max(0.0, float(np.dot(normal / length, LIGHT)))
        polygon = [renderer.project(*p) for p in corners]
        paint = (paint, shade) if skinned else tuple(int(c * shade) for c in paint)
        faces.append(((renderer.depth(*centres[part]), layer, renderer.depth(*centre)), polygon, paint))
    faces.sort(key=lambda f: f[0])
    return faces
