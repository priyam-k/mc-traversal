"""Routes over any block world, for a player that walks, steps up, drops and jumps.

planner.py and blockplan.py plan over platforms: a course is a handful of
surfaces with air between them. Natural ground is one big surface, so here the
planning is over single cells.

A cell (x, y, z) is a place to stand: a solid block at y - 1 and two blocks of
air at y and y + 1. A move goes from one cell to another:

    walk     to one of the 8 cells around, on the same level. A diagonal walk
             needs both corners it passes to be open.
    step     up one block to a cell around (a jump; it needs air above the head).
    drop     down 1 to 3 blocks to a cell around, by walking off the edge. 3 is
             the furthest fall that does no harm.
    corner   a diagonal move with one of its two corners walled off, so the
             player has to hop past the open one: along a ledge, up or down.
    jump N   across N blocks of air (or of lower ground), straight or at an
             angle, landing up to 1 block higher or 2 lower: a jump rises 1.25
             blocks first, so one that lands 3 lower is a fall of over 4, and
             that hurts. The sizes allowed are otherwise the ones the chain
             courses train (jump_between in tasks.py).
    around   2 blocks along and 1 across when the straight line is walled off
             but going out first, or in last, is not.
    neo N    past a wall N blocks long that stands in the straight line, through
             the open air beside it.

Each move has a cost, about the time it takes in blocks walked, with more added
for the moves a policy fails more often. The costs of the jumps are guesses
until they are fitted to a policy's own attempts, as planner.py does for the
courses.

Ground(blocks) finds every cell and every move once. Ground.to(x, y, z) then
gives the cheapest route to that goal from every cell at once (one search,
backwards from the goal), so a player that ends up somewhere it was not sent
has its new route already. Cells are known by their number in Ground.xyz.

Waypoints. A policy is not told every cell of its route, only a point a few
blocks on. Routes.target(cell) is that point for a player standing on the
cell: the furthest cell of its route that the route goes nearly straight to,
with nothing but walking, stepping and dropping on the way, and at most
SIGHT blocks off. A cell where a jump lands is always such a point, and so,
in effect, is the cell the jump is made from. The points are fixed in the
world (they depend on the goal, not on where the player is), so the player
closes in on one and then is given the next, as on a course.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .mc_env import SOLID

PAD = 5                         # blocks of padding around the world, so that no lookup needs a bounds check
KINDS = ("walk", "step", "drop", "corner", "around", "jump 1", "jump 2", "jump 3", "neo 1", "neo 2")
WALKS = ("walk", "step", "drop")
WALK, STEP, DROP, HOP = 0, 1, 2, 3        # places in KINDS; a kind from HOP on needs a jump timed and aimed
SIGHT = 6.0                     # furthest a waypoint is from a cell that is sent to it
STRAIGHT = 0.75                 # how far a route may bend away from the line to its waypoint


def _swept(points, half=0.15):
    """The columns under a line through the points, widened by `half` to either side."""
    cols = set()
    for (x0, z0), (x1, z1) in zip(points, points[1:]):
        n = max(int(math.hypot(x1 - x0, z1 - z0) / 0.05), 1)
        for i in range(n + 1):
            x, z = x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n
            for ox in (-half, half):
                for oz in (-half, half):
                    cols.add((math.floor(x + ox), math.floor(z + oz)))
    return cols


def _templates():
    """Every jump tried from a cell: (dx, dz, ways). A way is (kind, rises, cost,
    columns that must be open between take-off and landing); the first way that
    is open is the one used."""
    canonical = []
    for a, b in ((2, 0), (3, 0), (4, 0), (2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2), (3, 3)):
        reach = math.hypot(a - 1, max(b - 1, 0))                    # air crossed: edge to edge, or corner to corner
        rises = (1, 0, -1, -2) if reach <= 2.25 else (0, -1, -2)
        cols = _swept([(0.5, 0.5), (a + 0.5, b + 0.5)]) - {(0, 0), (a, b)}
        cost = 2.0 + math.hypot(a, b) + (1.0 if reach > 2.5 else 0.0)
        ways = [(f"jump {round(reach)}", rises, cost, sorted(cols))]
        if (a, b) == (2, 0):
            ways += [("neo 1", (0, -1), 8.0, [(0, s), (1, s), (2, s)]) for s in (1, -1)]
        if (a, b) == (3, 0):
            ways += [("neo 2", (0,), 12.0, [(0, s), (1, s), (2, s), (3, s)]) for s in (1, -1)]
        if (a, b) == (2, 1):
            ways += [("around", (1, 0, -1), 6.0, [(1, 0), (2, 0)]), ("around", (1, 0, -1), 6.0, [(0, 1), (1, 1)])]
        canonical.append((a, b, ways))
    out, seen = [], set()
    for a, b, ways in canonical:
        for turn in (lambda x, z: (x, z), lambda x, z: (-x, z), lambda x, z: (x, -z), lambda x, z: (-x, -z),
                     lambda x, z: (z, x), lambda x, z: (-z, x), lambda x, z: (z, -x), lambda x, z: (-z, -x)):
            if turn(a, b) in seen:
                continue
            seen.add(turn(a, b))
            out.append((*turn(a, b), [(kind, rises, cost, [turn(*c) for c in cols]) for kind, rises, cost, cols in ways]))
    return out


TEMPLATES = _templates()
AROUND = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class Ground:
    """Every place to stand in a block world and every move between them.

    xyz[i]     cell i: where the feet are
    into[j]    the moves that end on cell j, as (cell it starts on, cost, place of its kind in KINDS).
               Searches run backwards from a goal, so the moves are kept by where they end.
    count      how many moves there are of each kind"""

    def __init__(self, blocks):
        X, Y, Z = blocks.shape
        self.size = (X, Y, Z)
        # The simulator's world has walls at its sides and nothing above or below it
        solid = np.ones((X + 2 * PAD, Y + 2 * PAD, Z + 2 * PAD), dtype=bool)
        solid[PAD:PAD + X, PAD:PAD + Y, PAD:PAD + Z] = np.isin(blocks, SOLID)
        solid[PAD:PAD + X, PAD + Y:, PAD:PAD + Z] = False
        solid[PAD:PAD + X, :PAD, PAD:PAD + Z] = False
        stand = np.zeros_like(solid)
        stand[:, 1:-1] = solid[:, :-2] & ~solid[:, 1:-1] & ~solid[:, 2:]
        self._sx, self._sy = solid.shape[1] * solid.shape[2], solid.shape[2]
        flat = np.flatnonzero(stand.ravel()).tolist()                      # where each cell is in the padded array
        self._number = {f: i for i, f in enumerate(flat)}
        self.xyz = [(f // self._sx - PAD, f % self._sx // self._sy - PAD, f % self._sy - PAD) for f in flat]
        self._moves(solid.tobytes(), stand.tobytes(), flat)                # one byte a block: 1 or 0

    def at(self, x, y, z):
        """The number of the cell with the feet at (x, y, z), or None if that is no place to stand."""
        X, Y, Z = self.size
        if not (0 <= x < X and 0 <= z < Z and -PAD < y < Y + PAD - 1):
            return None
        return self._number.get((x + PAD) * self._sx + (y + PAD) * self._sy + z + PAD)

    def _moves(self, solid, stand, flat):
        sx, sy, number = self._sx, self._sy, self._number
        into = self.into = [[] for _ in flat]
        count = [0] * len(KINDS)
        corner, hops = KINDS.index("corner"), {kind: KINDS.index(kind) for kind in KINDS}
        for src, i in enumerate(flat):
            moves, ways = [], 0
            head = not solid[i + 2 * sy]                                # room to jump
            for dx, dz in AROUND:
                n, before = i + dx * sx + dz, len(moves)
                if dx and dz:
                    b, d = i + dx * sx, i + dz
                    # which of the two corners is open at the level of the feet (0), the head (1), and above (2, 3)
                    ob = [not solid[b + l * sy] for l in range(4)]
                    od = [not solid[d + l * sy] for l in range(4)]
                    if stand[n]:
                        if ob[0] and ob[1] and od[0] and od[1]:
                            moves.append((n, 1.41, WALK))
                        elif head and not solid[n + 2 * sy]:
                            for o, c in ((ob, b), (od, d)):
                                if o[0] and o[1] and o[2] and not stand[c]:
                                    moves.append((n, 2.5, corner))
                                    break
                    elif stand[n + sy]:
                        if head:
                            if ob[1] and ob[2] and od[1] and od[2]:
                                moves.append((n + sy, 2.4, STEP))
                            else:
                                for o, c in ((ob, b), (od, d)):
                                    if o[1] and o[2] and o[3] and not stand[c + sy]:
                                        moves.append((n + sy, 3.0, corner))
                                        break
                    else:
                        for k in (1, 2, 3):
                            if solid[n + (1 - k) * sy]:
                                break
                            if stand[n - k * sy]:
                                if not solid[n + sy]:
                                    if ob[0] and ob[1] and od[0] and od[1]:
                                        moves.append((n - k * sy, 1.4 + 0.3 * k, DROP))
                                    else:
                                        for o, c in ((ob, b), (od, d)):
                                            if k < 3 and o[0] and o[1] and not stand[c]:
                                                moves.append((n - k * sy, 2.0 + 0.3 * k, corner))
                                                break
                                break
                elif stand[n]:
                    moves.append((n, 1.0, WALK))
                elif stand[n + sy]:
                    if head:
                        moves.append((n + sy, 2.0, STEP))
                elif not solid[n + sy]:
                    for k in (1, 2, 3):
                        if solid[n + (1 - k) * sy]:
                            break
                        if stand[n - k * sy]:
                            moves.append((n - k * sy, 1.0 + 0.3 * k, DROP))
                            break
                # an easy way: on the level, a block up or a block down (and back)
                if len(moves) > before:
                    _, cost, kind = moves[-1]
                    ways += kind in (WALK, STEP) or (kind == DROP and cost < 1.75)
            if ways < 8 and head:
                # A jump is only looked for from a cell with no easy way out in some direction
                for dx, dz, options in TEMPLATES:
                    n = i + dx * sx + dz
                    for rise in (1, 0, -1, -2):
                        if stand[n + rise * sy]:
                            break
                    else:
                        continue
                    if any(solid[n + l * sy] for l in range(rise + 2, 3)):
                        continue
                    low = min(rise, 0)
                    for kind, rises, cost, cols in options:
                        if rise in rises and not any(solid[i + cx * sx + cz + l * sy] for cx, cz in cols
                                                     for l in range(low, 3)):
                            moves.append((n + rise * sy, cost + (1.0 if rise == 1 else 0.0), hops[kind]))
                            break
            for j, cost, kind in moves:
                into[number[j]].append((src, cost, kind))
                count[kind] += 1
        self.count = {kind: n for kind, n in zip(KINDS, count) if n}

    def to(self, x, y, z):
        return Routes(self, self.at(x, y, z))

    def under(self, x, y, z):
        """The cell a player with its feet at the point (x, y, z) stands on: the
        one under its middle, or the nearest one its feet reach over. None if
        it stands on nothing (in the air, or not on a level)."""
        level, best = round(y), None
        if abs(y - level) > 1e-3:
            return None
        for cx in {math.floor(x), math.floor(x - 0.3), math.floor(x + 0.3)}:
            for cz in {math.floor(z), math.floor(z - 0.3), math.floor(z + 0.3)}:
                cell = self.at(cx, level, cz)
                if cell is not None:
                    d = abs(cx + 0.5 - x) + abs(cz + 0.5 - z)
                    if best is None or d < best[0]:
                        best = (d, cell)
        return None if best is None else best[1]

    def nearest(self, start, point):
        """Of the cells that can be reached from cell `start`, the one nearest
        the point (x, y, z). For a goal that is not a cell of this world: too
        far away to be in the blocks, or in mid-air."""
        if not hasattr(self, "_out"):
            self._out = [[] for _ in self.xyz]
            for j, moves in enumerate(self.into):
                for i, cost, _ in moves:
                    self._out[i].append((j, cost))
        cost, heap = {start: 0.0}, [(0.0, start)]
        while heap:
            d, i = heapq.heappop(heap)
            if d > cost[i]:
                continue
            for j, c in self._out[i]:
                if d + c < cost.get(j, math.inf):
                    cost[j] = d + c
                    heapq.heappush(heap, (d + c, j))
        px, py, pz = point
        return min(cost, key=lambda i: (math.dist((self.xyz[i][0] + 0.5, self.xyz[i][1], self.xyz[i][2] + 0.5), (px, py, pz)), cost[i]))


class Routes:
    """The cheapest route to one goal cell from every cell that has one.
    Each of these is an array with a place for every cell of the Ground:

    cost    cost of the route from the cell (infinite: there is none)
    next    the cell its first move goes to
    kind    that move's kind, as its place in KINDS
    sent    the waypoint for a player standing on the cell
    left    length of the line through the waypoints from the cell to the goal"""

    def __init__(self, ground, goal):
        self.ground, self.goal = ground, goal
        n, xyz = len(ground.xyz), ground.xyz
        cost, nxt, kind, order = [math.inf] * n, [-1] * n, [0] * n, []
        cost[goal] = 0.0
        heap, into = [(0.0, goal)], ground.into
        while heap:
            d, j = heapq.heappop(heap)
            if d > cost[j]:
                continue
            order.append(j)
            for i, c, k in into[j]:
                if d + c < cost[i]:
                    cost[i], nxt[i], kind[i] = d + c, j, k
                    heapq.heappush(heap, (d + c, i))

        sent, left, point = [-1] * n, [0.0] * n, [False] * n
        sent[goal], point[goal] = goal, True
        for c in order[1:]:
            p = nxt[c]
            if kind[c] >= HOP:
                point[p] = True
            a = p if point[p] else sent[p]
            if a != p:
                # is the route from c to a (walking, stepping and dropping only) close to the straight line?
                (x0, _, z0), (x1, _, z1) = xyz[c], xyz[a]
                far = math.hypot(x1 - x0, z1 - z0)
                i, straight = p, far <= SIGHT
                while straight and i != a:
                    x, _, z = xyz[i]
                    straight = abs((x - x0) * (z1 - z0) - (z - z0) * (x1 - x0)) <= STRAIGHT * far
                    i = nxt[i]
                if not straight:
                    point[p] = True
                    a = p
            sent[c] = a
            left[c] = math.dist(xyz[c], xyz[a]) + left[a]
        self.cost, self.left = np.array(cost, dtype=np.float32), np.array(left, dtype=np.float32)
        self.next, self.sent = np.array(nxt, dtype=np.int32), np.array(sent, dtype=np.int32)
        self.kind = np.array(kind, dtype=np.uint8)

    def target(self, i):
        """Waypoints from cell i to the goal, as cells."""
        out, sent = [], self.sent
        while i != self.goal:
            i = int(sent[i])
            out.append(i)
        return out

    def route(self, i):
        """Every cell from i to the goal, and the kind of each move."""
        cells, kinds = [i], []
        while i != self.goal:
            kinds.append(KINDS[self.kind[i]])
            i = int(self.next[i])
            cells.append(i)
        return cells, kinds



def plan(blocks, feet, goal):
    """Waypoints for a player in a block array, from the blocks alone. For
    playing in the game, where the blocks are the box around the player.

    blocks   the block array, as MinecraftEnv.blocks
    feet     where the player's feet are, (x, y, z) in the array's coordinates
    goal     the point to get to, in the same coordinates. It may lie outside
             the array: the route then goes to the reachable cell nearest it.

    Returns (waypoints, arrives): the points to head for in order, each the
    middle of a cell at the height of the feet, as MinecraftEnv.waypoints
    takes them; and whether the last of them is the goal itself, not just the
    nearest the blocks allow. The list is empty when the player is not
    standing on anything (keep the last plan until it lands) or stands on the
    cell the route ends at."""
    ground = Ground(blocks)
    start = ground.under(*feet)
    if start is None:
        return [], False
    end = ground.nearest(start, goal)
    x, y, z = ground.xyz[end]
    arrives = math.dist((x + 0.5, y, z + 0.5), goal) < 1.0
    points = [ground.xyz[i] for i in Routes(ground, end).target(start)]
    return [(x + 0.5, float(y), z + 0.5) for x, y, z in points], arrives
