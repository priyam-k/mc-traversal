"""Natural ground: hills, a mountainside, ledges, trees. And the task of crossing it.

The courses in tasks.py are platforms over lava. Here the world is solid
ground all the way across, made the way the game's own terrain looks at the
scale of a player: a height for every column, and trees on top.

    hills      rolling ground, a block up or down at a time
    mountain   a mountainside rising in some direction, in stretches: benches,
               slopes of a block per block, and faces of 2 or more per block
               that cannot be climbed straight up. Where the direction is not
               along x or z a face is a diagonal staircase: ledges one block
               wide, columns that stick out of them, notches, corners to get
               around. The way up a face is along it.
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
from .pathfind import HOP, KINDS, Ground, Routes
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
        angle = rng.uniform(0, 2 * math.pi)
        along = (xs - X / 2) * math.cos(angle) + (zs - Z / 2) * math.sin(angle)       # blocks up the slope
        along = along + (_noise(rng, X, Z, rng.uniform(7, 12)) - 0.5) * rng.uniform(3, 9)     # so the faces wander
        # the rise along the slope, stretch by stretch
        reach = math.hypot(X, Z) / 2 + 6
        at, height, marks, heights = -reach, 0.0, [-reach], [0.0]
        while at < reach:
            length = rng.uniform(3, 8)
            kind = rng.random()
            slope = rng.uniform(0.1, 0.6) if kind < 0.35 else rng.uniform(0.8, 1.2) if kind < 0.6 else rng.uniform(1.5, 2.6)
            at, height = at + length, height + slope * length
            marks.append(at)
            heights.append(height)
        h = np.interp(along, marks, heights)
        h = h - np.median(h) + high * rng.uniform(0.35, 0.65) + rough
        # single columns a block higher or lower than their place on the slope
        odd = rng.random((X, Z))
        share = rng.uniform(0.0, 0.08)
        h = h + (odd < share) - (odd > 1 - share)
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


_worlds = OrderedDict()         # (size, styles, weights, number) -> World; the last KEPT used
KEPT = 300


class World:
    """One world: its blocks, the places to stand in it, and a few goals, each
    with the routes to it from everywhere (worked out the first time it is used)."""

    def __init__(self, size, styles, weights, number, goals):
        rng = np.random.default_rng(number)
        self.style = styles[int(rng.choice(len(styles), p=weights))]
        self.blocks = make_terrain(rng, size, self.style)
        self.ground = Ground(self.blocks)
        X, _, Z = size
        inside = [i for i, (x, _, z) in enumerate(self.ground.xyz) if 2 <= x < X - 2 and 2 <= z < Z - 2]
        self.goals = [inside[int(i)] for i in rng.integers(len(inside), size=goals)]
        self._routes, self._starts = {}, {}

    def routes(self, goal):
        if goal not in self._routes:
            self._routes[goal] = Routes(self.ground, goal)
        return self._routes[goal]

    def starts(self, goal, near, far):
        """Cells with a route to the goal, between near and far blocks from it in a straight line."""
        if (goal, near, far) not in self._starts:
            xyz = np.array(self.ground.xyz)
            apart = np.hypot(xyz[:, 0] - xyz[goal, 0], xyz[:, 2] - xyz[goal, 2])
            self._starts[goal, near, far] = np.flatnonzero((apart >= near) & (apart <= far) & np.isfinite(self.routes(goal).cost))
        return self._starts[goal, near, far]


def world(size, styles, weights, number, goals=8):
    """World `number` of the given make: always the same blocks and goals.
    Finding a world's moves and routes takes many times longer than playing an
    episode in it, so the worlds are numbered, drawn from a fixed set, and kept
    once made."""
    key = (size, styles, None if weights is None else tuple(weights), number, goals)
    if key in _worlds:
        _worlds.move_to_end(key)
        return _worlds[key]
    _worlds[key] = World(size, styles, weights, number, goals)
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
               them, one of its goals (each world has `goals` of them), and
               then a start.
    first      number of the first of those worlds. Worlds with other numbers
               are other worlds: test a policy on ones it was not trained on.
    hard       chance that the start is the one, of 6 drawn, whose route has
               the most hops and jumps in it; otherwise the first drawn. Most
               routes between two random cells are plain walking.
    reach      how close to the goal counts as there, standing on its level

    Falls cost health as in the game (the environment's fall_damage); the
    planner never asks for one that does.

    The episode also ends as a death if the player stands where no route leads
    to the goal (a pit).

    self.moves counts how the planned moves went, by kind: [made, not made].
    A move is made if the next cell the player stands on is closer to the goal
    by the route's cost than the one it left."""

    def __init__(self, styles=STYLES, weights=None, size=(40, 48, 40), distance=(8, 22), worlds=256, first=0, goals=8, hard=0.5, reach=0.8):
        self.styles, self.weights = tuple(styles), weights
        self.size, self.distance, self.worlds, self.first = tuple(size), distance, worlds, first
        self.goals, self.hard, self.reach, self.moves = goals, hard, reach, {}

    def build(self, env, rng):
        env.resize(self.size)
        X, Y, Z = self.size
        near, far = self.distance
        starts = ()
        while not len(starts):
            made = world(self.size, self.styles, self.weights, self.first + int(rng.integers(self.worlds)), self.goals)
            goal = made.goals[int(rng.integers(len(made.goals)))]
            starts = made.starts(goal, near, far)
        self.style, self.blocks, self.ground = made.style, made.blocks, made.ground
        routes, ground = made.routes(goal), made.ground
        drawn = [int(starts[i]) for i in rng.integers(len(starts), size=6)]
        start = drawn[0]
        if rng.random() < self.hard:
            def hops(i):
                kinds = routes.kind[routes.route(i)[0][:-1]]
                return (kinds >= HOP).sum() + 0.25 * (kinds == 1).sum()
            start = max(drawn, key=hops)
        env.blocks[:] = self.blocks
        self.routes, self.at, self.done, self.stranded = routes, start, False, False
        self.route_kinds = routes.route(start)[1]
        x, y, z = ground.xyz[start]
        env.goal = ground.xyz[goal]
        env.pos = [x + 0.5, float(y), z + 0.5]
        env.yaw = float(rng.uniform(-180, 180))
        self._send(env)
        self._base = max(self._far(env), float(routes.left[start]) + 1.0)

    def _send(self, env):
        xyz = self.ground.xyz
        env.waypoints = [(xyz[i][0] + 0.5, float(xyz[i][1]), xyz[i][2] + 0.5) for i in self.routes.target(self.at) or [self.at]]
        env.waypoint_index = 0

    def _standing(self, env):
        """The cell the player stands on: the one under its middle, or the nearest one its feet reach over."""
        x, y, z = env.pos[0], round(env.pos[1]), env.pos[2]
        best = None
        for cx in {math.floor(x), math.floor(x - 0.3), math.floor(x + 0.3)}:
            for cz in {math.floor(z), math.floor(z - 0.3), math.floor(z + 0.3)}:
                cell = self.ground.at(cx, y, cz)
                if cell is not None:
                    d = abs(cx + 0.5 - x) + abs(cz + 0.5 - z)
                    if best is None or d < best[0]:
                        best = (d, cell)
        return None if best is None else best[1]

    def update(self, env):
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
        self.moves.setdefault(self.planned(), [0, 0])[0 if cost[here] < cost[self.at] else 1] += 1
        if cost[here] == math.inf:
            self.stranded = env.dead = True
            return
        self.at = here
        self._send(env)

    def planned(self):
        """The kind of the move the player is sent to make from where it stands."""
        return KINDS[self.routes.kind[self.at]]

    def potential(self, env):
        return self._base - (math.dist(env.pos, env.waypoints[0]) + float(self.routes.left[self.routes.sent[self.at]]))

    def finished(self, env):
        return self.done

    def _far(self, env):
        # as for a course world (32 x 8 x 32), though this one is bigger: the size of the potential sets
        # what standing still costs (see Task._far), and that should be the same on a hill as on a course
        return math.hypot(32, 8, 32)

    def respawn_point(self, env):
        x, y, z = self.ground.xyz[self.at]
        return (x + 0.5, float(y), z + 0.5)

    def info(self, env):
        return {"terrain": self.style, "stranded": self.stranded}
