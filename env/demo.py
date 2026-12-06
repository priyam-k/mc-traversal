"""A recorded run of a neo, kept as the player's state before each decision.

The states are measured from the wall, not from the world:
    along   blocks past the wall's near face, in the direction of travel
            (negative on the run-up)
    left    blocks left of the middle of the path
    up      blocks above the top of the path
with the speed split the same way and the facing counted from straight down
the path. So one recording fits every neo with that wall length, whichever of
the four ways it runs, and its mirror image is a jump round the wall's other
side.

The keys pressed are kept too, one row per decision: forward (0 none, 1 W,
2 S), strafe (0 none, 1 A, 2 D), jump, sprint, sneak, and the turn speed in
degrees per tick. Row i was pressed in state i, so there is one more state
than there are rows: the last state is where the run ended.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .mc_env import PLAYER_HEIGHT, SNEAK_HEIGHT

DEMOS = Path(__file__).resolve().parent.parent / "demos"
COLUMNS = ("along", "left", "up", "v_along", "v_left", "v_up", "yaw", "pitch",
           "on_ground", "sprinting", "sneaking", "fall_distance", "hit_wall", "jump_delay")


def neo_frame(wall, way):
    """Where a neo's wall is and which way the path runs past it. wall is the
    box of path blocks under the wall, (x0, x1, z0, z1, y); way is (dx, dz).
    Returns the point all states are measured from (the middle of the path at
    the wall's near face, on top of the path) and the facing, in degrees, that
    looks straight down the path."""
    x0, x1, z0, z1, y = wall
    dx, dz = way
    ox = (x0 if dx > 0 else x1 + 1) if dx else x0 + 0.5
    oz = (z0 if dz > 0 else z1 + 1) if dz else z0 + 0.5
    return (ox, y + 1.0, oz), math.degrees(math.atan2(-dx, dz))


def _turn(angle):
    return (angle + 180.0) % 360.0 - 180.0


def to_local(env, wall, way):
    """The player's state as one row of COLUMNS, measured from this wall."""
    (ox, oy, oz), yaw0 = neo_frame(wall, way)
    fx, fz = way                    # along the path
    lx, lz = fz, -fx                # to its left
    rx, rz = env.pos[0] - ox, env.pos[2] - oz
    vx, vy, vz = env.vel
    return np.array([
        rx * fx + rz * fz, rx * lx + rz * lz, env.pos[1] - oy,
        vx * fx + vz * fz, vx * lx + vz * lz, vy,
        _turn(env.yaw - yaw0), env.pitch,
        env.on_ground, env.sprinting, env.sneaking, env.fall_distance, env.hit_wall, env.jump_delay,
    ], dtype=np.float64)


def to_world(row, wall, way, mirror=False):
    """The inverse of to_local: a player state for env.set_player_state().
    mirror=True swaps left and right first."""
    (ox, oy, oz), yaw0 = neo_frame(wall, way)
    fx, fz = way
    lx, lz = fz, -fx
    along, left, up, v_along, v_left, v_up, yaw, pitch, on_ground, sprinting, sneaking, fall, hit, delay = map(float, row)
    if mirror:
        left, v_left, yaw = -left, -v_left, -yaw
    return {
        "pos": [ox + along * fx + left * lx, oy + up, oz + along * fz + left * lz],
        "vel": [v_along * fx + v_left * lx, v_up, v_along * fz + v_left * lz],
        "yaw": _turn(yaw + yaw0), "pitch": pitch,
        "on_ground": bool(on_ground), "sprinting": bool(sprinting), "sneaking": bool(sneaking),
        "height": SNEAK_HEIGHT if sneaking else PLAYER_HEIGHT,
        "fall_distance": fall, "hit_wall": bool(hit), "jump_delay": int(delay),
    }


class Demo:
    """states: one row of COLUMNS per decision, plus the end state.
    keys: the keys pressed in each state but the last.
    wall_len: the wall length it was recorded on. ticks: game ticks per decision."""

    def __init__(self, states, keys, wall_len, ticks):
        self.states, self.keys = np.asarray(states, dtype=np.float64), np.asarray(keys, dtype=np.float64)
        self.wall_len, self.ticks = int(wall_len), int(ticks)
        assert len(self.states) == len(self.keys) + 1

    def __len__(self):
        return len(self.states)

    @classmethod
    def load(cls, name):
        """name: a file in demos/ without the .npz, or a path."""
        path = Path(name) if str(name).endswith(".npz") else DEMOS / f"{name}.npz"
        with np.load(path) as f:
            return cls(f["states"], f["keys"], f["wall_len"], f["ticks"])

    def save(self, name):
        path = Path(name) if str(name).endswith(".npz") else DEMOS / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, states=self.states, keys=self.keys, wall_len=self.wall_len, ticks=self.ticks,
                 columns=np.array(COLUMNS))

    def place(self, env, wall, way, index, mirror=False):
        """Put the player into state `index` of the run, at this wall."""
        env.set_player_state(to_world(self.states[index], wall, way, mirror))

    def action(self, env, index, mirror=False):
        """The env action that presses row `index` of the keys."""
        forward, strafe, jump, sprint, sneak, turn = self.keys[index]
        if mirror:
            strafe, turn = {0: 0, 1: 2, 2: 1}[int(strafe)], -turn
        bins = np.asarray(env.turn_bins)
        t = int(np.argmin(np.abs(bins - turn)))
        assert abs(bins[t] - turn) < 1e-9, f"this env has no turn speed of {turn} degrees per tick"
        still = int(np.argmin(np.abs(bins)))
        return np.array([forward, strafe, jump, sprint, sneak, 0, 0, t, still], dtype=np.int64)
