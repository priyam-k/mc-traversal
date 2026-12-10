"""Natural ground: hills, a mountainside, ledges, trees. And the task of crossing it.

The courses in tasks.py are platforms over lava. Here the world is solid
ground all the way across, made the way the game's own terrain looks at the
scale of a player: a height for every column, and trees on top.

    hills      rolling ground, a block up or down at a time
    mountain   a steep side, rising about a block per block in some direction.
               Where that direction is not along x or z the side is a diagonal
               staircase: ledges one block wide, columns that stick out of
               them, corners to get around.
    cliffs     gentle ground cut into terraces 2 or 3 blocks high, with the
               uncut ground between them as the way up
    forest     gentle ground under oak trees, their tops close enough to cross

Every block is stone to the simulator, leaves included: the policy only ever
sees solid or not.

TerrainTask puts the player on one cell and a goal on another, and plans the
route with pathfind.py. The player is given waypoints along the route, as on
a course. The route is planned from every cell at once, so wherever the
player lands it is sent on from there.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from .mc_env import AIR, STONE
from .pathfind import Ground
from .tasks import Task

STYLES = ("hills", "mountain", "cliffs", "forest")


def _noise(rng, X, Z, cell):
    """Smooth random values in 0..1: random numbers on a grid `cell` blocks apart, blended between."""
    gx, gz = int(X / cell) + 3, int(Z / cell) + 3
    grid = rng.random((gx, gz))
    xs, zs = np.arange(X) / cell + rng.random(), np.arange(Z) / cell + rng.random()
    x0, z0 = xs.astype(int), zs.astype(int)
    tx, tz = xs - x0, zs - z0
    tx, tz = tx * tx * (3 - 2 * tx), tz * tz * (3 - 2 * tz)
    a, b = grid[x0][:, z0], grid[x0 + 1][:, z0]
    c, d = grid[x0][:, z0 + 1], grid[x0 + 1][:, z0 + 1]
    return (a * (1 - tx)[:, None] + b * tx[:, None]) * (1 - tz)[None, :] + (c * (1 - tx)[:, None] + d * tx[:, None]) * tz[None, :]


def _oak(blocks, rng, x, z, top):
    """An oak on the ground block (x, top, z): a trunk 4 to 6 high, two layers of
    leaves 5 wide around its top two blocks, two layers 3 wide above those."""
    X, Y, Z = blocks.shape
    h = int(rng.integers(4, 7))
    for y, r in ((top + h - 2, 2), (top + h - 1, 2), (top + h, 1), (top + h + 1, 1)):
        for dx in range(-r, r + 1):
            for dz in range(-r, r + 1):
                corner = abs(dx) == r and abs(dz) == r
                if corner and (y == top + h + 1 or rng.random() < 0.5):
                    continue
                if 0 <= x + dx < X and 0 <= z + dz < Z and y < Y:
                    blocks[x + dx, y, z + dz] = STONE
    blocks[x, top + 1:top + h + 1, z] = STONE


def make_terrain(rng, size, style):
    """A world of the given style. Returns the block array."""
    X, Y, Z = size
    high = Y - 12                                   # tallest the ground gets: a tree and a jump still fit above it
    xs, zs = np.arange(X)[:, None], np.arange(Z)[None, :]
    rough = (_noise(rng, X, Z, rng.uniform(4, 6)) - 0.5) * rng.uniform(0.5, 2.0)
    trees = 0.0
    if style == "mountain":
        angle, slope = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 1.3)
        h = high * rng.uniform(0.3, 0.7) + slope * ((xs - X / 2) * math.cos(angle) + (zs - Z / 2) * math.sin(angle))
        h = h + (_noise(rng, X, Z, rng.uniform(6, 10)) - 0.5) * rng.uniform(2, 6) + rough
        trees = 0.01 if rng.random() < 0.3 else 0.0
    else:
        amount = rng.uniform(1, 3) if style == "forest" else rng.uniform(3, 9)
        h = high * rng.uniform(0.2, 0.5) + (_noise(rng, X, Z, rng.uniform(9, 16)) - 0.5) * amount + rough
        if style == "cliffs":
            step = int(rng.integers(2, 4))
            cut = _noise(rng, X, Z, rng.uniform(8, 14)) > rng.uniform(0.3, 0.5)
            h = np.where(cut, np.floor(h / step) * step, h)
        trees = rng.uniform(0.02, 0.05) if style == "forest" else (0.008 if rng.random() < 0.4 else 0.0)
    top = np.clip(np.floor(h), 1, high).astype(int)
    blocks = np.zeros(size, dtype=np.int8)
    blocks[np.arange(Y)[None, :, None] <= top[:, None, :]] = STONE
    if trees:
        apart = int(rng.integers(3, 6)) if style == "forest" else 5
        trunks = []
        for _ in range(int(trees * X * Z * 4)):
            x, z = int(rng.integers(2, X - 2)), int(rng.integers(2, Z - 2))
            if len(trunks) < trees * X * Z and all(max(abs(x - a), abs(z - b)) >= apart for a, b in trunks):
                trunks.append((x, z))
        for x, z in trunks:
            _oak(blocks, rng, x, z, int(top[x, z]))
    return blocks


_worlds = OrderedDict()         # (size, styles, weights, number) -> (style, blocks, Ground); the last KEPT used
KEPT = 300


def world(size, styles, weights, number):
    """World `number` of the given make: always the same blocks. Finding a
    world's moves takes several times longer than playing an episode in it, so
    the worlds are numbered, drawn from a fixed set, and kept once made."""
    key = (size, styles, None if weights is None else tuple(weights), number)
    if key in _worlds:
        _worlds.move_to_end(key)
        return _worlds[key]
    rng = np.random.default_rng(number)
    style = styles[int(rng.choice(len(styles), p=weights))]
    blocks = make_terrain(rng, size, style)
    _worlds[key] = (style, blocks, Ground(blocks))
    if len(_worlds) > KEPT:
        _worlds.popitem(last=False)
    return _worlds[key]


class TerrainTask(Task):
    """Cross natural ground to a goal, along waypoints from pathfind.py.

    styles, weights  the kinds of world, and the chance of each (default: equal)
    size       the world, in blocks. It is taller than a course world, so the
               environment is resized for the episode (env.resize).
    distance   least and most blocks from start to goal, in a straight line
    worlds     how many different worlds there are. An episode draws one of
               them, then its own start and goal.
    first      number of the first of those worlds. Worlds with other numbers
               are other worlds: test a policy on ones it was not trained on.
    fall       falling further than this many blocks ends the episode as a
               death. The game takes half a heart per block fallen beyond 3;
               the planner never asks for a drop of more than 3.
    reach      how close to the goal counts as there, standing on its level

    The episode also ends as a death if the player stands where no route leads
    to the goal (a pit).

    self.moves counts how the planned moves went, by kind: [made, not made].
    A move is made if the next cell the player stands on is closer to the goal
    by the route's cost than the one it left."""

    def __init__(self, styles=STYLES, weights=None, size=(40, 48, 40), distance=(8, 22), worlds=256, first=0, fall=6, reach=0.8):
        self.styles, self.weights = tuple(styles), weights
        self.size, self.distance, self.worlds, self.first = tuple(size), distance, worlds, first
        self.fall, self.reach, self.moves = fall, reach, {}

    def build(self, env, rng):
        env.resize(self.size)
        X, Y, Z = self.size
        near, far = self.distance
        starts = None
        while not starts:
            number = self.first + int(rng.integers(self.worlds))
            self.style, self.blocks, ground = world(self.size, self.styles, self.weights, number)
            self.ground = ground
            for _ in range(4):
                goal = ground.cells[int(rng.integers(len(ground.cells)))]
                gx, gy, gz = ground.cell(goal)
                if not (2 <= gx < X - 2 and 2 <= gz < Z - 2):
                    continue
                routes = ground.to(gx, gy, gz)
                starts = [i for i in routes.cost if near <= math.hypot(ground.cell(i)[0] - gx, ground.cell(i)[2] - gz) <= far]
                if starts:
                    break
        start = starts[int(rng.integers(len(starts)))]
        env.blocks[:] = self.blocks
        self.routes, self.at, self.done, self.stranded = routes, start, False, False
        self.route_kinds = routes.route(start)[1]
        x, y, z = ground.cell(start)
        env.goal = (gx, gy, gz)
        env.pos = [x + 0.5, float(y), z + 0.5]
        env.yaw = float(rng.uniform(-180, 180))
        self._send(env)
        self._base = max(self._far(env), routes.left[start] + 1.0)

    def _send(self, env):
        ground = self.ground
        env.waypoints = [(x + 0.5, float(y), z + 0.5) for x, y, z in map(ground.cell, self.routes.target(self.at))]
        if not env.waypoints:                       # standing on the goal cell
            x, y, z = ground.cell(self.at)
            env.waypoints = [(x + 0.5, float(y), z + 0.5)]
        env.waypoint_index = 0

    def _standing(self, env):
        """The cell the player stands on: the one under its middle, or the nearest one its feet reach over."""
        x, y, z = env.pos[0], round(env.pos[1]), env.pos[2]
        best = None
        for cx in {math.floor(x), math.floor(x - 0.3), math.floor(x + 0.3)}:
            for cz in {math.floor(z), math.floor(z - 0.3), math.floor(z + 0.3)}:
                if self.ground.standable(cx, y, cz):
                    d = abs(cx + 0.5 - x) + abs(cz + 0.5 - z)
                    if best is None or d < best[0]:
                        best = (d, self.ground.index(cx, y, cz))
        return None if best is None else best[1]

    def update(self, env):
        if env.fall_distance > self.fall:
            env.dead = True
            return
        if not env.on_ground or self.done:
            return
        gx, gy, gz = env.goal
        if abs(env.pos[1] - gy) < 1e-6 and math.hypot(env.pos[0] - gx - 0.5, env.pos[2] - gz - 0.5) < self.reach:
            self.done = True
            return
        here = self._standing(env)
        if here is None or here == self.at:
            return
        cost = self.routes.cost
        if self.at in self.routes.kind:
            made = here in cost and cost[here] < cost[self.at]
            self.moves.setdefault(self.routes.kind[self.at], [0, 0])[0 if made else 1] += 1
        if here not in cost:
            self.stranded = env.dead = True
            return
        self.at = here
        self._send(env)

    def potential(self, env):
        target = self.routes.sent.get(self.at, self.at)
        return self._base - (math.dist(env.pos, env.waypoints[0]) + self.routes.left[target])

    def finished(self, env):
        return self.done

    def respawn_point(self, env):
        x, y, z = self.ground.cell(self.at)
        return (x + 0.5, float(y), z + 0.5)

    def info(self, env):
        return {"terrain": self.style, "stranded": self.stranded}
