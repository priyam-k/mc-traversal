"""Routes over any block world, for a player that walks, steps up, drops and jumps.

planner.py and blockplan.py plan over platforms: a course is a handful of
surfaces with air between them. Natural ground is one big surface, so here the
planning is over single cells.

A cell (x, y, z) is a place to stand: a solid block at y - 1 and two blocks of
air at y and y + 1. A move goes from one cell to another:

    walk     to one of the 8 cells around, on the same level. A diagonal walk
             needs both corners it passes to be open.
    step     up one block to a cell around (a jump; it needs air above the head).
    drop     down 1 to 3 blocks to a cell around, by walking off the edge.
    corner   a diagonal move with one of its two corners walled off, so the
             player has to hop past the open one: along a ledge, up or down.
    jump N   across N blocks of air (or of lower ground), straight or at an
             angle, landing up to 1 block higher or 3 lower. The sizes allowed
             are the ones the chain courses train (jump_between in tasks.py).
    around   2 blocks along and 1 across when the straight line is walled off
             but going out first, or in last, is not.
    neo N    past a wall N blocks long that stands in the straight line, through
             the open air beside it.

Each move has a cost, about the time it takes in blocks walked, with more added
for the moves a policy fails more often. The costs of the jumps are guesses
until they are fitted to a policy's own attempts, as planner.py does for the
courses.

Ground(blocks) finds every cell and every move once. Ground.to(goal) then
gives the cheapest route to the goal from every cell at once (one search,
backwards from the goal), so a player that ends up somewhere it was not sent
has its new route already.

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
WALKS = ("walk", "step", "drop")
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
        rises = (1, 0, -1, -2, -3) if reach <= 2.25 else (0, -1, -2, -3)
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
    Searches run backwards from a goal, so the moves are kept by where they end."""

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
        self._solid, self._stand = solid.tobytes(), stand.tobytes()        # one byte a cell: 1 or 0
        self.cells = np.flatnonzero(stand.ravel()).tolist()
        self._moves()

    def index(self, x, y, z):
        return (x + PAD) * self._sx + (y + PAD) * self._sy + z + PAD

    def cell(self, i):
        x, rest = divmod(i, self._sx)
        y, z = divmod(rest, self._sy)
        return x - PAD, y - PAD, z - PAD

    def standable(self, x, y, z):
        X, Y, Z = self.size
        return 0 <= x < X and 0 <= z < Z and 0 <= y < Y + PAD - 1 and self._stand[self.index(x, y, z)]

    def _moves(self):
        """self.into[j] = [(i, cost, kind)]: every move that ends on cell j. self.count: moves of each kind."""
        solid, stand, sx, sy = self._solid, self._stand, self._sx, self._sy
        into = self.into = {i: [] for i in self.cells}
        self.count = {}
        for i in self.cells:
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
                            moves.append((n, 1.41, "walk"))
                        elif head and not solid[n + 2 * sy]:
                            for o, c in ((ob, b), (od, d)):
                                if o[0] and o[1] and o[2] and not stand[c]:
                                    moves.append((n, 2.5, "corner"))
                                    break
                    elif stand[n + sy]:
                        if head:
                            if ob[1] and ob[2] and od[1] and od[2]:
                                moves.append((n + sy, 2.4, "step"))
                            else:
                                for o, c in ((ob, b), (od, d)):
                                    if o[1] and o[2] and o[3] and not stand[c + sy]:
                                        moves.append((n + sy, 3.0, "corner"))
                                        break
                    else:
                        for k in (1, 2, 3):
                            if solid[n + (1 - k) * sy]:
                                break
                            if stand[n - k * sy]:
                                if not solid[n + sy]:
                                    if ob[0] and ob[1] and od[0] and od[1]:
                                        moves.append((n - k * sy, 1.4 + 0.3 * k, "drop"))
                                    else:
                                        for o, c in ((ob, b), (od, d)):
                                            if o[0] and o[1] and not stand[c]:
                                                moves.append((n - k * sy, 2.0 + 0.3 * k, "corner"))
                                                break
                                break
                elif stand[n]:
                    moves.append((n, 1.0, "walk"))
                elif stand[n + sy]:
                    if head:
                        moves.append((n + sy, 2.0, "step"))
                elif not solid[n + sy]:
                    for k in (1, 2, 3):
                        if solid[n + (1 - k) * sy]:
                            break
                        if stand[n - k * sy]:
                            moves.append((n - k * sy, 1.0 + 0.3 * k, "drop"))
                            break
                # an easy way: on the level, a block up or a block down (and back)
                if len(moves) > before:
                    kind, cost = moves[-1][2], moves[-1][1]
                    ways += kind in ("walk", "step") or (kind == "drop" and cost < 1.75)
            if ways < 8 and head:
                # A jump is only looked for from a cell with no easy way out in some direction
                for dx, dz, options in TEMPLATES:
                    n = i + dx * sx + dz
                    for rise in (1, 0, -1, -2, -3):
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
                            moves.append((n + rise * sy, cost + (1.0 if rise == 1 else 0.0), kind))
                            break
            for j, cost, kind in moves:
                into[j].append((i, cost, kind))
                self.count[kind] = self.count.get(kind, 0) + 1

    def to(self, x, y, z):
        return Routes(self, self.index(x, y, z))


class Routes:
    """The cheapest route to one goal cell from every cell that has one.

    cost[i]    cost of the route from cell i (cells are Ground's indices)
    next[i]    the cell its first move goes to, and kind[i] that move's kind
    target(i)  the waypoint for a player standing on cell i, and the ones after it
    left[i]    length of the line through those waypoints, from cell i to the goal"""

    def __init__(self, ground, goal):
        self.ground, self.goal = ground, goal
        cost, nxt, kind, order = {goal: 0.0}, {}, {}, []
        heap, into = [(0.0, goal)], ground.into
        while heap:
            d, j = heapq.heappop(heap)
            if d > cost[j]:
                continue
            order.append(j)
            for i, c, k in into[j]:
                if d + c < cost.get(i, math.inf):
                    cost[i], nxt[i], kind[i] = d + c, j, k
                    heapq.heappush(heap, (d + c, i))
        self.cost, self.next, self.kind = cost, nxt, kind

        cell = ground.cell
        sent, points, left = {goal: goal}, {goal}, {goal: 0.0}
        for c in order[1:]:
            p = nxt[c]
            if kind[c] not in WALKS:
                points.add(p)
            a = p if p in points else sent[p]
            if a != p and not self._straight(c, a):
                points.add(p)
                a = p
            sent[c] = a
            left[c] = math.dist(cell(c), cell(a)) + left[a]
        self.sent, self.left = sent, left

    def _straight(self, c, a):
        """Whether the route from c to a (walking, stepping and dropping only)
        stays close to the straight line between them."""
        cell = self.ground.cell
        (x0, _, z0), (x1, _, z1) = cell(c), cell(a)
        far = math.hypot(x1 - x0, z1 - z0)
        if far > SIGHT:
            return False
        i = self.next[c]
        while i != a:
            x, _, z = cell(i)
            if abs((x - x0) * (z1 - z0) - (z - z0) * (x1 - x0)) > STRAIGHT * far:
                return False
            i = self.next[i]
        return True

    def target(self, i):
        """Waypoints from cell i to the goal, as cells."""
        out = []
        while i != self.goal:
            i = self.sent[i]
            out.append(i)
        return out

    def route(self, i):
        """Every cell from i to the goal, and the kind of each move."""
        cells, kinds = [i], []
        while i != self.goal:
            kinds.append(self.kind[i])
            i = self.next[i]
            cells.append(i)
        return cells, kinds
