"""Planning from the blocks alone: no list of platforms, no kinds of jump.

planner.py is told what the course is made of: these platforms, this one a
gap of 3 from that one, a neo here. That only works on courses a generator
made. Here the same two jobs are done from the block array.

Reading the world (read). A cell is standable if it is a solid block with two
blocks of air above it. Standable cells at the same height that touch form a
surface: what the generators call a platform, found and not given. A neo's
run-up belongs to the platform it runs from, and the far side of its wall is
a surface of its own, because the cells under the wall are not standable.
A candidate move joins two surfaces whose nearest cells are within `reach`
blocks of air and whose heights differ by a block up or two down. Most
candidates are real jumps, some are neos, and some cannot be made at all:
nothing here says which. That is the model's job.

Pricing a move (BlockModel). The chance that the policy makes a move is
predicted from what the blocks look like from the take-off: a height map of
the ground ahead, turned to face the landing (view). A wall in the way, the
size of the landing, the length of the run-up and other platforms nearby are
all in that picture, so none of them needs a name. The model is a small
network fitted to the policy's own attempts, as the success model in
planner.py is, and it plugs into the same route search.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from env.mc_env import AIR, DIAMOND, SOLID

AHEAD = np.arange(-2, 10)       # the height map: from 2 blocks behind the take-off to 9 ahead,
SIDE = np.arange(-6, 7)         # and 6 to either side
EXTRAS = 5                      # distance, rise, and how the player arrived (see view)
REACH = 4.0                     # most air between two surfaces for a candidate move
RISES = (-2, 1)                 # lowest and highest change of height for one


def top_of(blocks):
    """The height map: for every column (x, z), the y of its highest solid
    block, or -1 if it has none (lava, or nothing)."""
    ys = np.arange(blocks.shape[1])[None, :, None]
    return np.where(np.isin(blocks, SOLID), ys, -1).max(axis=1)


def largest_box(cells):
    """The biggest rectangle of cells inside a set of (x, z) cells."""
    best = (0, None)
    for x0, z0 in sorted(cells):
        x1, limit = x0, None
        while (x1, z0) in cells:
            z1 = z0
            while (x1, z1 + 1) in cells:
                z1 += 1
            limit = z1 if limit is None else min(limit, z1)
            area = (x1 - x0 + 1) * (limit - z0 + 1)
            if area > best[0]:
                best = (area, (x0, x1, z0, limit))
            x1 += 1
    return best[1]


def read(blocks, reach=REACH, rises=RISES):
    """The surfaces in a world and the candidate moves between them.

    Returns (surfaces, edges). A surface is a list of boxes (x0, x1, z0, z1, y)
    that together cover its cells, the biggest first: that one is where a
    player sent to the surface is told to go. edges[a][b] = ("move", {"reach":
    blocks of air between the nearest cells, "rise": blocks climbed})."""
    solid = np.isin(blocks, SOLID)
    air = blocks == AIR
    clear = np.ones_like(air)
    clear[:, :-1] &= air[:, 1:]
    clear[:, :-2] &= air[:, 2:]
    stand = solid & (blocks != DIAMOND) & clear          # the diamond is a goal, not ground
    seen, surfaces, cells_of = set(), [], []
    for x, y, z in map(tuple, np.argwhere(stand)):
        if (x, y, z) in seen:
            continue
        seen.add((x, y, z))
        cells, queue = set(), [(x, z)]
        for cx, cz in queue:
            cells.add((cx, cz))
            for nx, nz in ((cx + 1, cz), (cx - 1, cz), (cx, cz + 1), (cx, cz - 1)):
                if (0 <= nx < blocks.shape[0] and 0 <= nz < blocks.shape[2] and stand[nx, y, nz]
                        and (nx, y, nz) not in seen):
                    seen.add((nx, y, nz))
                    queue.append((nx, nz))
        boxes, left = [], set(cells)
        while left:
            x0, x1, z0, z1 = largest_box(left)
            boxes.append((x0, x1, z0, z1, int(y)))
            left -= {(i, j) for i in range(x0, x1 + 1) for j in range(z0, z1 + 1)}
        surfaces.append(boxes)
        cells_of.append(np.array(sorted(cells)))

    edges = {i: {} for i in range(len(surfaces))}
    for a in range(len(surfaces)):
        for b in range(len(surfaces)):
            rise = surfaces[b][0][4] - surfaces[a][0][4]
            if a == b or not rises[0] <= rise <= rises[1]:
                continue
            apart = np.abs(cells_of[a][:, None, :] - cells_of[b][None, :, :]) - 1      # air along x and along z
            between = float(np.hypot(*np.maximum(apart, 0).transpose(2, 0, 1)).min())
            if between <= reach:
                edges[a][b] = ("move", {"reach": between, "rise": rise})
    return surfaces, edges


def view(top, src, dst, came):
    """What a move looks like from its take-off, as one row of numbers.

    top    the height map (top_of)
    src    where the player stands, (x, y, z) with y the height of its feet
    dst    where it is sent, the same way
    came   the direction (dx, dz) it arrived in, or None

    The row is a grid of heights around src, turned so that dst is straight
    ahead: for each point AHEAD blocks forward and SIDE blocks to the left,
    the height of the ground there against the block stood on, in thirds of a
    block and cut off at 3 either way (no ground at all counts as 3 down).
    Then: the distance to dst, the rise to it, whether the player has moved
    yet, and the cosine and sine of the turn from the way it came to this
    move (0 and 0 if it has not)."""
    fx, fz = dst[0] - src[0], dst[2] - src[2]
    far = math.hypot(fx, fz)
    fx, fz = (fx / far, fz / far) if far > 1e-6 else (1.0, 0.0)
    lx, lz = fz, -fx
    ix = np.floor(src[0] + AHEAD[:, None] * fx + SIDE[None, :] * lx).astype(np.intp)
    iz = np.floor(src[2] + AHEAD[:, None] * fz + SIDE[None, :] * lz).astype(np.intp)
    inside = (ix >= 0) & (ix < top.shape[0]) & (iz >= 0) & (iz < top.shape[1])
    high = np.where(inside, top[np.clip(ix, 0, top.shape[0] - 1), np.clip(iz, 0, top.shape[1] - 1)], -1)
    grid = np.where(high < 0, -1.0, np.clip((high - (src[1] - 1)) / 3.0, -1.0, 1.0))
    if came is None:
        arrived = (0.0, 0.0, 0.0)
    else:
        norm = math.hypot(*came)
        arrived = (1.0, (came[0] * fx + came[1] * fz) / norm, (came[0] * lx + came[1] * lz) / norm)
    return np.concatenate([grid.ravel(), [far / 8.0, (dst[1] - src[1]) / 2.0, *arrived]])


def mirrored(rows):
    """The same moves seen in a mirror: left and right swapped."""
    rows = np.asarray(rows, dtype=np.float64)
    grid = rows[:, :-EXTRAS].reshape(len(rows), len(AHEAD), len(SIDE))[:, :, ::-1]
    extras = rows[:, -EXTRAS:].copy()
    extras[:, -1] *= -1.0
    return np.concatenate([grid.reshape(len(rows), -1), extras], axis=1)


def describe(task, a, b, came):
    """view() for the move from platform a to platform b of a sprawl or scatter
    task: from the cell of a nearest to where b's waypoint is. Works the same
    whether the task's platforms are its generator's or were read from the
    blocks."""
    if getattr(task, "_top_for", None) is not task.nodes:    # one height map per course
        task._top, task._top_for = top_of(task.blocks), task.nodes
    x0, x1, z0, z1, y = task.nodes[b]
    dst = ((x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2)
    best = None
    for bx0, bx1, bz0, bz1, by in task.areas[a]:
        x = min(max(math.floor(dst[0]), bx0), bx1) + 0.5
        z = min(max(math.floor(dst[2]), bz0), bz1) + 0.5
        d = math.hypot(x - dst[0], z - dst[2])
        if best is None or d < best[0]:
            best = (d, (x, by + 1.0, z))
    return view(task._top, best[1], dst, came)


class BlockModel:
    """chance(move) from view(move): two hidden layers of `width` tanh units
    and a sigmoid."""

    def __init__(self, layers, attempts=0):
        self.layers, self.attempts = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64))
                                      for w, b in layers], int(attempts)

    def chance(self, rows):
        h = np.asarray(rows, dtype=np.float64)
        for w, b in self.layers[:-1]:
            h = np.tanh(h @ w.T + b)
        w, b = self.layers[-1]
        return 1.0 / (1.0 + np.exp(-(h @ w.T + b)[..., 0]))

    @classmethod
    def fit(cls, rows, made, check_rows, check_made, width=64, epochs=300, patience=25, seed=0):
        """Fit to (rows, made) by gradient descent on the log loss, every move
        also shown mirrored. The network has far more weights than the
        success model in planner.py has, so it can learn the attempts by
        heart: (check_rows, check_made) are attempts it is not fitted to, and
        the weights kept are those from the pass where the loss on them was
        lowest. Returns (model, that loss)."""
        import torch

        torch.manual_seed(seed)
        x = torch.tensor(np.concatenate([rows, mirrored(rows)]), dtype=torch.float32)
        y = torch.tensor(np.concatenate([made, made]), dtype=torch.float32)
        cx, cy = torch.tensor(np.asarray(check_rows), dtype=torch.float32), torch.tensor(np.asarray(check_made), dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], width), torch.nn.Tanh(),
                                  torch.nn.Linear(width, width), torch.nn.Tanh(), torch.nn.Linear(width, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        loss_of = torch.nn.BCEWithLogitsLoss()
        best, kept, since = math.inf, None, 0
        for _ in range(epochs):
            order = torch.randperm(len(x))
            for i in range(0, len(x), 256):
                rows_i = order[i:i + 256]
                opt.zero_grad()
                loss_of(net(x[rows_i])[:, 0], y[rows_i]).backward()
                opt.step()
            with torch.no_grad():
                now = float(loss_of(net(cx)[:, 0], cy))
            if now < best - 1e-4:
                best, kept, since = now, [p.detach().clone() for p in net.parameters()], 0
            else:
                since += 1
                if since >= patience:
                    break
        return cls([(kept[i].numpy(), kept[i + 1].numpy()) for i in range(0, len(kept), 2)], len(made)), best

    def save(self, path):
        np.savez(path, attempts=self.attempts, **{f"{'wb'[j]}{i}": part for i, layer in enumerate(self.layers)
                                                    for j, part in enumerate(layer)})

    @classmethod
    def load(cls, path):
        saved = np.load(Path(path))
        return cls([(saved[f"w{i}"], saved[f"b{i}"]) for i in range(sum(k.startswith("w") for k in saved.files))],
                   saved["attempts"])
