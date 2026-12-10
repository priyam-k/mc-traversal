"""Stray blocks: stone put near a course where it cannot change how the course is played.

A course is played once, clean, and every position the player's body passed through is kept. A stray
may then go in any air cell within 4 blocks of that path (2 levels below the feet to 3 above), as long
as the body, grown by a whole block on every side, never overlapped it. The keys that finished the
clean course finish the cluttered one too, tick for tick: nothing they touch has changed.
"""

import math

import numpy as np

from env import AIR


def record_path(env):
    """Make env keep (x, y, z, height) after every tick. Returns the list; empty it at each reset."""
    path, tick = [], env._tick

    def recorded(*keys):
        tick(*keys)
        path.append((*env.pos, env.height))

    env._tick = recorded
    return path


def stray_cells(env, path, rng, count):
    """Up to `count` cells for strays, given the path of a clean run of the course env is now set to."""
    X, Y, Z = env.size
    points = np.array(path)
    near, clear = np.zeros(env.size, bool), np.ones(env.size, bool)
    for x, y, z, _ in points[::2]:
        y0 = math.floor(y)
        near[int(max(x - 4, 0)):int(min(x + 5, X)), max(y0 - 2, 1):min(y0 + 4, Y), int(max(z - 4, 0)):int(min(z + 5, Z))] = True
    for x, y, z, height in points:
        clear[max(math.floor(x - 1.3), 0):math.floor(x + 1.3) + 1,
              max(math.floor(y - 1.0), 0):math.floor(y + height + 1.0) + 1,
              max(math.floor(z - 1.3), 0):math.floor(z + 1.3) + 1] = False
    cells = np.argwhere(near & clear & (env.blocks == AIR))
    chosen = cells[rng.choice(len(cells), size=min(count, len(cells)), replace=False)] if len(cells) else []
    return [tuple(int(v) for v in cell) for cell in chosen]
