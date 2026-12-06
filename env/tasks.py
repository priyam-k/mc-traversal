"""Tasks for MinecraftEnv: world layout, reward and end condition.

A task decides these things and nothing else:
    build(env, rng)   lay out the blocks, place the player, choose the goal
    potential(env)    "how close to done" score used for reward shaping
    finished(env)     True once the task has been achieved
    update(env)       optional, runs after every game tick (ChainTask uses it
                      to move on to the next waypoint)

The reward each decision is
    -step_penalty + gamma * potential(s') - potential(s)
plus success_reward on success or -death_penalty on death. The shaping term is
skipped on the final step.

To add a task (parkour, bridging, ...), subclass Task and add it to TASKS.
"""

from __future__ import annotations

import math
from functools import partial

from .mc_env import AIR, DIAMOND, LAVA, STONE


class Task:
    step_penalty = 0.01
    success_reward = 10.0
    death_penalty = 5.0

    def build(self, env, rng):
        raise NotImplementedError

    def potential(self, env):
        return self._far(env) - env.horizontal_distance_to_goal()

    def finished(self, env):
        raise NotImplementedError

    def update(self, env):
        pass

    def respawn_point(self, env):
        """Where env.respawn() puts the player: the last waypoint reached.
        None for a task without waypoints."""
        return None

    def info(self, env):
        """Extra entries for the info dict that env.step() and env.reset() return."""
        return {}

    def demo_points(self):
        """How many start points a recorded demo gives this task (0: it has none)."""
        return 0

    def set_demo_start(self, index, spread=None):
        """Choose which point of the demo episodes start from. See NeoBackTask."""

    def _far(self, env):
        """Longest distance in the world. Added to every potential to keep it
        positive: with gamma < 1 a negative potential pays a little every step
        for standing still far from the goal, a positive one charges for it."""
        return math.hypot(*env.size)

    def outcome(self, env):
        """Returns (terminated, success, reward bonus)."""
        if env.dead:
            return True, False, -self.death_penalty
        if self.finished(env):
            return True, True, self.success_reward
        return False, False, 0.0

    # Shared helpers

    def _floor(self, env):
        X, _, Z = env.size
        env.fill(0, X, 0, 1, 0, Z, STONE)

    def _spawn(self, env, x, z, yaw):
        env.pos = [x + 0.5, 1.0, z + 0.5]
        env.yaw = yaw


class ReachTask(Task):
    """Stage A: walk to a diamond block on flat ground.
    Random goal, random spawn, random facing."""

    def __init__(self, min_distance=4.0, touch_distance=1.3):
        self.min_distance = min_distance
        self.touch_distance = touch_distance

    def build(self, env, rng):
        X, _, Z = env.size
        self._floor(env)
        gx, gz = int(rng.integers(1, X - 1)), int(rng.integers(1, Z - 1))
        while True:
            sx, sz = int(rng.integers(1, X - 1)), int(rng.integers(1, Z - 1))
            if (sx - gx) ** 2 + (sz - gz) ** 2 >= self.min_distance ** 2:
                break
        env.blocks[gx, 1, gz] = DIAMOND
        env.goal = (gx, 1, gz)
        self._spawn(env, sx, sz, float(rng.uniform(-180, 180)))

    def finished(self, env):
        return env.horizontal_distance_to_goal() < self.touch_distance

class ParkourTask(ReachTask):
    """Parkour: the diamond sits on a small island in the middle of a square
    lava moat. On each of the four sides a lane of stone platforms crosses the
    moat, with a lava gap before every platform and before the island, so
    reaching the diamond takes `jumps` jumps in a row.

    Seen from above, drawn with gap=1 (D diamond, # stone, ~ lava):

        # # # # # # # # # # # # #
        # ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ #
        # ~ ~ ~ ~ # # # ~ ~ ~ ~ #
        # ~ ~ ~ ~ # # # ~ ~ ~ ~ #
        # ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ #
        # ~ # # ~ # # # ~ # # ~ #
        # ~ # # ~ # D # ~ # # ~ #
        # ~ # # ~ # # # ~ # # ~ #
        # ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ #
        # ~ ~ ~ ~ # # # ~ ~ ~ ~ #
        # ~ ~ ~ ~ # # # ~ ~ ~ ~ #
        # ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ #
        # # # # # # # # # # # # #

    Simplifications: everything is at floor height, the layout is the same on
    all four sides, and only the island position, spawn and facing are random.

    jumps     lava gaps to cross (1 = just the moat, no platforms)
    gap       width of each lava gap in blocks
    platform  depth of each platform in blocks
    lane      half-width of the lane (1 = platforms 3 blocks wide)
    """

    ISLAND = 1      # half-width of the island (1 = 3x3 blocks)

    def __init__(self, jumps=2, gap=2, platform=2, lane=1, **kwargs):
        super().__init__(**kwargs)
        self.jumps, self.gap, self.platform, self.lane = jumps, gap, platform, lane
        self.moat = jumps * gap + (jumps - 1) * platform    # total width of the moat

    def build(self, env, rng):
        X, _, Z = env.size
        reach = self.ISLAND + self.moat             # blocks from the diamond to the far edge of the moat
        assert min(X, Z) >= 2 * reach + 4, "world too small for this parkour course"
        cx = int(rng.integers(reach + 1, X - 1 - reach))
        cz = int(rng.integers(reach + 1, Z - 1 - reach))

        for x in range(X):
            for z in range(Z):
                dx, dz = abs(x - cx), abs(z - cz)
                ring = max(dx, dz)                  # which square ring around the diamond
                side = min(dx, dz)                  # distance from the middle of a lane
                block = STONE
                if self.ISLAND < ring <= reach:     # inside the moat
                    k = ring - self.ISLAND - 1      # 0 at the gap next to the island
                    in_gap = k % (self.gap + self.platform) < self.gap
                    if in_gap or side > self.lane:
                        block = LAVA
                env.blocks[x, 0, z] = block
        env.blocks[cx, 1, cz] = DIAMOND
        env.goal = (cx, 1, cz)

        while True:                                 # spawn on the land outside the moat
            sx, sz = int(rng.integers(1, X - 1)), int(rng.integers(1, Z - 1))
            if max(abs(sx - cx), abs(sz - cz)) > reach:
                break
        self._spawn(env, sx, sz, float(rng.uniform(-180, 180)))


class ClimbTask(ReachTask):
    """Parkour that goes up: a chain of floating platforms over a lava floor,
    each one higher than the last, ending at a platform with the diamond.

    Side view with the defaults (P player, D diamond, # stone, ~ lava):

                                        D
                                      # # #
                            # #
                  # #
        P
      # # #
      ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~

    The player starts on a 3x3 pad at floor level. Each jump crosses `gap`
    blocks of air and climbs `rise` blocks. The middle platforms are
    `platform` blocks square and the last one is 3x3 with the diamond in its
    centre. Falling lands in the lava, which ends the episode. With
    turns=True the chain can turn left or right between jumps.

    A jump of 2 across and 1 up cannot be made at walking speed; it needs a
    sprint jump.

    jumps     number of jumps (platforms after the starting pad)
    gap       blocks of air between platforms
    rise      blocks each platform is higher than the one before
    platform  side length of the middle platforms
    turns     allow the chain to change direction
    """

    def __init__(self, jumps=3, gap=2, rise=1, platform=2, turns=True, **kwargs):
        super().__init__(**kwargs)
        self.jumps, self.gap, self.rise = jumps, gap, rise
        self.platform, self.turns = platform, turns

    def _layout(self, env, rng):
        """Pick the platform rectangles: a list of (x0, x1, z0, z1), ends
        included, starting with the pad. Returns None if the chain leaves the
        world, so the caller can try again."""
        X, _, Z = env.size
        x0, z0 = int(rng.integers(1, X - 4)), int(rng.integers(1, Z - 4))
        rects = [(x0, x0 + 2, z0, z0 + 2)]
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        d = directions[int(rng.integers(4))]
        for k in range(1, self.jumps + 1):
            if self.turns and k > 1 and rng.random() < 0.5:
                d = [(d[1], d[0]), (-d[1], -d[0])][int(rng.integers(2))]   # turn left or right
            size = 3 if k == self.jumps else self.platform
            px0, px1, pz0, pz1 = rects[-1]
            along = (px0, px1) if d[0] else (pz0, pz1)       # previous extent along the jump
            across = (pz0, pz1) if d[0] else (px0, px1)      # and sideways to it
            step = d[0] or d[1]
            if step > 0:
                a0 = along[1] + self.gap + 1
                a1 = a0 + size - 1
            else:
                a1 = along[0] - self.gap - 1
                a0 = a1 - size + 1
            spare = (across[1] - across[0] + 1) - size       # slide sideways within the overlap
            shift = int(rng.integers(0, abs(spare) + 1)) * (1 if spare >= 0 else -1)
            c0 = across[0] + shift
            c1 = c0 + size - 1
            rect = (a0, a1, c0, c1) if d[0] else (c0, c1, a0, a1)
            if not (1 <= rect[0] and rect[1] <= X - 2 and 1 <= rect[2] and rect[3] <= Z - 2):
                return None
            rects.append(rect)
        return rects

    def build(self, env, rng):
        X, Y, Z = env.size
        assert Y >= self.jumps * self.rise + 2, "world not tall enough for this climb"
        rects = None
        while rects is None:
            rects = self._layout(env, rng)

        env.fill(0, X, 0, 1, 0, Z, LAVA)
        for k, (x0, x1, z0, z1) in enumerate(rects):
            env.fill(x0, x1 + 1, k * self.rise, k * self.rise + 1, z0, z1 + 1, STONE)
        x0, _, z0, _ = rects[-1]
        top = self.jumps * self.rise + 1
        env.blocks[x0 + 1, top, z0 + 1] = DIAMOND
        env.goal = (x0 + 1, top, z0 + 1)
        sx, _, sz, _ = rects[0]
        self._spawn(env, sx + 1, sz + 1, float(rng.uniform(-180, 180)))

    def potential(self, env):
        return self._far(env) - env.eye_distance_to_goal()   # height counts too

    def finished(self, env):
        on_top = env.pos[1] >= env.goal[1] - 0.5
        return on_top and env.horizontal_distance_to_goal() < self.touch_distance


class JumpTask(ReachTask):
    """Stage B: same as ReachTask, but an obstacle runs across the whole world
    between the player and the diamond: a lava trench (1 to max_width blocks
    wide) or a wall one block high. Either one needs a jump. A 2-block trench
    is possible at walking speed but needs a jump from the very edge."""

    def __init__(self, obstacles=("trench", "wall"), max_width=1, **kwargs):
        super().__init__(**kwargs)
        self.obstacles = tuple(obstacles)
        self.max_width = max_width

    def build(self, env, rng):
        X, _, Z = env.size
        self._floor(env)
        kind = self.obstacles[int(rng.integers(len(self.obstacles)))]
        width = int(rng.integers(1, self.max_width + 1)) if kind == "trench" else 1
        z0 = int(rng.integers(Z // 2 - 2, Z // 2 + 1))
        if kind == "trench":
            env.fill(0, X, 0, 1, z0, z0 + width, LAVA)
        else:
            env.fill(0, X, 1, 2, z0, z0 + width, STONE)

        near = int(rng.integers(1, z0 - 1))                 # z before the obstacle
        far = int(rng.integers(z0 + width + 1, Z - 1))      # z after it
        if rng.random() < 0.5:                              # which side is which
            near, far = far, near
        gx, sx = int(rng.integers(1, X - 1)), int(rng.integers(1, X - 1))
        env.blocks[gx, 1, far] = DIAMOND
        env.goal = (gx, 1, far)
        self._spawn(env, sx, near, float(rng.uniform(-180, 180)))


class MineTask(ReachTask):
    """Stage C: reach the diamond block, aim at it and break it by holding
    left click. The block is at foot level or eye level."""

    def __init__(self, aim_weight=1.0, progress_weight=3.0, **kwargs):
        super().__init__(**kwargs)
        self.aim_weight = aim_weight
        self.progress_weight = progress_weight

    def build(self, env, rng):
        super().build(env, rng)
        if rng.random() < 0.5:                              # raise it one block
            gx, _, gz = env.goal
            env.blocks[gx, 1, gz] = STONE
            env.blocks[gx, 2, gz] = DIAMOND
            env.goal = (gx, 2, gz)

    def potential(self, env):
        distance = env.eye_distance_to_goal()
        phi = self._far(env) - distance
        if distance < 4.0:                                  # within reach
            phi += self.aim_weight * env.aim_alignment()
        if env.mine_target == env.goal:
            phi += self.progress_weight * env.mine_progress / env.break_ticks
        return phi

    def finished(self, env):
        return env.get_block(*env.goal) == AIR


class NeoTask(ReachTask):
    """Neo: a jump around a wall. A straight stone path one block wide runs
    over lava toward +Z, and a wall stands on it. The wall is too tall to jump
    onto, so the player has to jump out sideways over the lava, pass the wall
    in the air and curve back onto the path behind it.

    Seen from above with the defaults (P player, D diamond, # path, W wall,
    ~ lava), +Z to the right:

        ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
        ~ P # # # W # # # # D ~
        ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~

    The layout is always the same; nothing is random. The path is at floor
    height (y=0) in the middle of the world, the player starts on its first
    block facing along it, and the diamond stands on its last block. Success
    needs the player to be standing (not in the air) next to the diamond.

    length   blocks of path, counting the start block and the diamond's block
    neo      blocks of path the wall covers (1 = a "1 neo", 2 = a "2 neo")
    height   height of the wall in blocks; 2 or more cannot be jumped
    """

    MIN_RUN = 2     # fewest free path blocks allowed before and after the wall

    def __init__(self, length=10, neo=1, height=3, **kwargs):
        super().__init__(**kwargs)
        self.length, self.neo, self.height = length, neo, height

    def layout(self, env):
        """Returns (x, z0, wall0): the path's x, its first z, and the wall's
        first z. The path is z0 .. z0+length-1, the wall wall0 .. wall0+neo-1."""
        X, _, Z = env.size
        z0 = (Z - self.length) // 2
        return X // 2, z0, z0 + (self.length - self.neo) // 2

    def build(self, env, rng):
        X, Y, Z = env.size
        assert self.neo >= 1, "neo must be at least 1"
        assert self.height >= 2, "a wall under 2 blocks high can be jumped onto"
        assert Y >= self.height + 1, "world not tall enough for this wall"
        assert X >= 5 and Z >= self.length + 2, "world too small for this neo course"
        x, z0, wall0 = self.layout(env)
        end = z0 + self.length - 1                  # the diamond's block
        before, after = wall0 - z0, end - (wall0 + self.neo)
        assert min(before, after) >= self.MIN_RUN, "path too short for this neo: not enough run-up or landing room"

        env.fill(0, X, 0, 1, 0, Z, LAVA)
        env.fill(x, x + 1, 0, 1, z0, end + 1, STONE)
        env.fill(x, x + 1, 1, 1 + self.height, wall0, wall0 + self.neo, STONE)
        env.blocks[x, 1, end] = DIAMOND
        env.goal = (x, 1, end)
        self._spawn(env, x, z0, 0.0)

    def finished(self, env):
        return env.on_ground and super().finished(env)


class ChainTask(Task):
    """A chain of floating platforms over lava, with a waypoint on each one.

    Every jump is drawn at random: how far (`gap` blocks of air), up one, level
    or down one, straight on or a turn left/right, and the size of the platform
    landed on. The chain starts on a 3x3 pad and ends on a 3x3 pad with the
    diamond in its middle. Falling lands in the lava.

    With neo above 0, some links are a neo instead of a jump: a path one block
    wide runs on from the platform, with a wall standing on it that is too
    tall to jump. The player has to jump out sideways, pass the wall in the
    air and curve back onto the path. Seen from above (# path, W wall):

        platform  # # # # W W # # # #
                  run-up        landing (the next waypoint)

    The player is given the waypoint on the next platform as its target, and
    the one after that. Landing on a platform moves the target on; landing
    further along the chain skips the ones in between. The last waypoint is
    the diamond itself: landing on the last platform is not enough, the
    player has to walk up to the diamond and stand next to it. After a neo
    that means staying on the path for the rest of the landing strip.

    The shaping potential is the distance left along the whole route: to the
    current waypoint, plus every leg after it. Measured only to the current
    waypoint it would jump back up each time the target moved on, and the
    player would be charged for making progress.

    jumps      number of links, or (fewest, most) to draw it per episode
    sizes      side lengths the middle platforms are drawn from, per side
    gap_up     widest gap for a jump that climbs one block
    gap_flat   widest gap for a level jump
    gap_down   widest gap for a jump that drops one block
               (the defaults were checked in the simulator: each is makeable
               at 4 ticks per decision, also from a 1x1 onto a 1x1)
    turns      allow the chain to change direction
    skip       chance of leaving a middle waypoint out, so the player has to
               cross more than one platform to reach its target (never more
               than two left out in a row)
    neo        chance that a link is a neo instead of a jump
    neo_len    wall lengths a neo is drawn from, in blocks of path covered
    touch_distance  how close (seen from above, to the diamond's middle) counts
               as reaching it. Right up against it is 0.8.
    """

    RUNWAY = 4          # free path blocks before a neo's wall, and after it (as in NeoTask)
    WALL_HEIGHT = 3

    def __init__(self, jumps=(3, 6), sizes=(1, 2), gap_up=2, gap_flat=3, gap_down=3, turns=True, skip=0.0,
                 neo=0.0, neo_len=(1, 2), touch_distance=1.3):
        self.jumps = (jumps, jumps) if isinstance(jumps, int) else tuple(jumps)
        self.sizes = tuple(sizes)
        self.max_gap = {1: gap_up, 0: gap_flat, -1: gap_down}
        self.turns, self.skip = turns, skip
        self.neo, self.neo_len = neo, tuple(neo_len)
        self.touch_distance = touch_distance

    def _layout(self, env, rng):
        """Pick the course. Boxes are (x0, x1, z0, z1, y), ends included, y the
        height of the block. Returns None if the chain leaves the world or
        runs into itself, so the caller tries again; otherwise a dict with
            pads     where the player stands: the start pad, then one per link
            kinds    "start", then "jump" or "neo" for each link
            paths    the whole strip of each neo (run-up, under the wall, landing)
            walls    the path blocks each wall stands on
            ways     the direction each neo runs in, as (dx, dz)
            diamond  the diamond's block"""
        X, Y, Z = env.size
        top = Y - 2 if self.neo == 0 else Y - 1 - self.WALL_HEIGHT     # highest block a platform may be
        jumps = int(rng.integers(self.jumps[0], self.jumps[1] + 1))
        x0, z0 = int(rng.integers(1, X - 4)), int(rng.integers(1, Z - 4))
        y = int(rng.integers(0, top + 1))
        pads, kinds, paths, walls, ways = [(x0, x0 + 2, z0, z0 + 2, y)], ["start"], [], [], []
        taken = [pads[0]]                                    # ground covered so far, one box per link
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        d = directions[int(rng.integers(4))]

        def touches(a, b, clear=1):                          # fewer than `clear` blocks between them, seen from above
            return (a[0] <= b[1] + clear and b[0] <= a[1] + clear
                    and a[2] <= b[3] + clear and b[2] <= a[3] + clear)

        for k in range(1, jumps + 1):
            if self.turns and k > 1 and rng.random() < 0.5:
                d = [(d[1], d[0]), (-d[1], -d[0])][int(rng.integers(2))]   # turn left or right
            last = k == jumps
            px0, px1, pz0, pz1, _ = pads[-1]
            along = (px0, px1) if d[0] else (pz0, pz1)       # previous extent along the way we are going
            across = (pz0, pz1) if d[0] else (px0, px1)      # and sideways to it
            forward = d[0] + d[1] > 0

            if self.neo > 0 and rng.random() < self.neo:
                # A path joined straight onto the previous platform: run-up, wall, landing
                n = self.neo_len[int(rng.integers(len(self.neo_len)))]
                c = across[0] + int(rng.integers(across[1] - across[0] + 1))
                count = self.RUNWAY + n + self.RUNWAY + (1 if last else 0)      # the diamond gets its own block
                cells = [along[1] + 1 + i if forward else along[0] - 1 - i for i in range(count)]

                def span(part):
                    return (min(part), max(part), c, c, y) if d[0] else (c, c, min(part), max(part), y)

                ground = span(cells)
                wall = span(cells[self.RUNWAY:self.RUNWAY + n])
                pad = span(cells[self.RUNWAY + n:2 * self.RUNWAY + n])
                diamond = span(cells[-1:])
                diamond = (diamond[0], y + 1, diamond[2])
                kind, joined = "neo", True
            else:
                rises = [r for r in (-1, 0, 1) if 0 <= y + r <= top]
                rise = rises[int(rng.integers(len(rises)))]
                gap = int(rng.integers(1, self.max_gap[rise] + 1))
                y += rise
                if last:
                    length = width = 3
                else:
                    length = self.sizes[int(rng.integers(len(self.sizes)))]    # along the jump
                    width = self.sizes[int(rng.integers(len(self.sizes)))]     # across it
                if forward:
                    a0 = along[1] + gap + 1
                    a1 = a0 + length - 1
                else:
                    a1 = along[0] - gap - 1
                    a0 = a1 - length + 1
                spare = (across[1] - across[0] + 1) - width      # slide sideways, keeping the two in line
                shift = int(rng.integers(0, abs(spare) + 1)) * (1 if spare >= 0 else -1)
                c0 = across[0] + shift
                c1 = c0 + width - 1
                ground = pad = (a0, a1, c0, c1, y) if d[0] else (c0, c1, a0, a1, y)
                diamond = (pad[0] + 1, y + 1, pad[2] + 1)
                kind, joined, wall = "jump", False, None

            if not (1 <= ground[0] and ground[1] <= X - 2 and 1 <= ground[2] and ground[3] <= Z - 2):
                return None
            # At least one block clear of everything else. A neo's path joins
            # the platform it starts from, but nothing may come within two
            # blocks of a wall: the way round it has to be over open lava.
            for i, other in enumerate(taken):
                if touches(ground, other) and not (joined and i == len(taken) - 1):
                    return None
            if any(touches(ground, w, clear=2) for w in walls):
                return None
            if wall is not None and any(touches(wall, other, clear=2) for other in taken):
                return None
            pads.append(pad)
            kinds.append(kind)
            taken.append(ground)
            if kind == "neo":
                paths.append(ground)
                walls.append(wall)
                ways.append(d)
        return {"pads": pads, "kinds": kinds, "paths": paths, "walls": walls, "ways": ways, "diamond": diamond}

    def build(self, env, rng):
        X, _, Z = env.size
        course = None
        while course is None:
            course = self._layout(env, rng)
        pads = self.pads = course["pads"]
        self.kinds, self.walls, self.ways = course["kinds"], course["walls"], course["ways"]

        env.fill(0, X, 0, 1, 0, Z, LAVA)
        for x0, x1, z0, z1, y in pads + course["paths"]:
            env.fill(x0, x1 + 1, y, y + 1, z0, z1 + 1, STONE)
        for x0, x1, z0, z1, y in self.walls:
            env.fill(x0, x1 + 1, y + 1, y + 1 + self.WALL_HEIGHT, z0, z1 + 1, STONE)
        env.blocks[course["diamond"]] = DIAMOND
        env.goal = course["diamond"]
        x0, _, z0, _, y = pads[0]
        env.pos = [x0 + 1.5, y + 1.0, z0 + 1.5]
        env.yaw = float(rng.uniform(-180, 180))

        # One waypoint per platform after the pad (the middle of its top), then the diamond
        kept, dropped = [], 0
        for k in range(1, len(pads)):
            last = k == len(pads) - 1
            if not last and dropped < 2 and rng.random() < self.skip:
                dropped += 1
            else:
                kept.append(k)
                dropped = 0
        self._targets = [pads[k] for k in kept]
        env.waypoints = [((x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2) for x0, x1, z0, z1, y in self._targets]
        gx, gy, gz = env.goal
        env.waypoints.append((gx + 0.5, float(gy), gz + 0.5))      # at the diamond's foot, level with the platform top
        env.waypoint_index = 0

        # Distance from each waypoint to the end of the route
        self._rest = [0.0] * len(env.waypoints)
        for i in range(len(env.waypoints) - 2, -1, -1):
            self._rest[i] = self._rest[i + 1] + math.dist(env.waypoints[i], env.waypoints[i + 1])
        self._base = max(self._far(env), math.dist(env.pos, env.waypoints[0]) + self._rest[0] + 1.0)

    def _standing_on(self, env, pad):
        x0, x1, z0, z1, y = pad
        return (env.on_ground and y + 1 - 1e-6 <= env.pos[1] <= y + 2 + 1e-6
                and x0 - 0.3 < env.pos[0] < x1 + 1.3 and z0 - 0.3 < env.pos[2] < z1 + 1.3)

    def respawn_point(self, env):
        i = min(env.waypoint_index, len(self._targets))
        x0, x1, z0, z1, y = self.pads[0] if i == 0 else self._targets[i - 1]
        x, z = (x0 + x1 + 1) / 2, (z0 + z1 + 1) / 2
        if env.get_block(int(x), y + 1, int(z)) != AIR:         # the diamond is in the middle of the last platform
            x, z = x0 + 0.5, z0 + 0.5
        return (x, y + 1.0, z)

    def _at_diamond(self, env):
        return (env.on_ground and env.pos[1] >= env.goal[1] - 1e-6
                and env.horizontal_distance_to_goal() < self.touch_distance)

    def update(self, env):
        if self._at_diamond(env):
            env.waypoint_index = len(env.waypoints)
            return
        for i in range(len(self._targets) - 1, env.waypoint_index - 1, -1):
            if self._standing_on(env, self._targets[i]):
                env.waypoint_index = i + 1
                break

    def potential(self, env):
        i = min(env.waypoint_index, len(env.waypoints) - 1)
        return self._base - (math.dist(env.pos, env.waypoints[i]) + self._rest[i])

    def finished(self, env):
        return env.waypoint_index >= len(env.waypoints)


class MixTask(Task):
    """Each episode is one of several tasks, drawn at random. The player is
    not told which one it got; it has to tell from what it sees.

    tasks    names from TASKS
    weights  chance of each, in the same order (default: equal)
    """

    def __init__(self, tasks=("chain", "neos"), weights=None):
        self.tasks = [make_task(name) for name in tasks]
        self.weights = weights
        self.current = self.tasks[0]

    def build(self, env, rng):
        self.current = self.tasks[int(rng.choice(len(self.tasks), p=self.weights))]
        self.current.build(env, rng)

    def potential(self, env):
        return self.current.potential(env)

    def finished(self, env):
        return self.current.finished(env)

    def update(self, env):
        self.current.update(env)

    def respawn_point(self, env):
        return self.current.respawn_point(env)

    def outcome(self, env):
        return self.current.outcome(env)

    def info(self, env):
        return self.current.info(env)

    def demo_points(self):
        return max(task.demo_points() for task in self.tasks)

    def set_demo_start(self, index, spread=None):
        for task in self.tasks:
            task.set_demo_start(index, spread)


class NeoBackTask(ChainTask):
    """One neo, started part-way through a recorded run of it.

    A hard neo is never found by trying things from the start pad: the player
    has to back up, sprint-jump, jump again on landing and curve in, and it is
    paid nothing until all of that works. So the episode starts from a state
    out of a run that did work (the demo, see env/demo.py), first from its
    very end, where the player has just landed behind the wall and only has to
    walk to the diamond. Once it manages that, training moves the start one
    decision earlier (set_demo_start), and so on back through the landing,
    the second jump, the first jump, the run-up and the setup at the wall,
    until it starts on the run-up facing the wall.

    Not every episode starts at that earliest point (the frontier). A share
    of them, `spread`, start from a random point after it. Always starting
    from the one exact point teaches a single narrow line of play from it: a
    first step that lands a hair off that line is lost, and points passed
    long ago are forgotten, because nothing starts there any more.

    Only the starting state comes from the demo. The player is never shown
    which keys the demo pressed; it finds its own way from each start, with
    the usual reward.

    The course is the start pad, one neo of the demo's wall length and the
    diamond. Which way it runs is random, and half the time the demo is
    mirrored, so the jump goes round the wall's other side.

    demo    a file in demos/
    start   the frontier: the earliest point episodes start from (default:
            the last point, just landed)
    spread  share of episodes that start from a random later point instead
    """

    def __init__(self, demo="neo3", start=None, spread=0.5, **kwargs):
        from .demo import Demo
        self.demo = Demo.load(demo)
        super().__init__(jumps=1, neo=1.0, neo_len=(self.demo.wall_len,), **kwargs)
        self.demo_start, self.spread = len(self.demo) - 1, spread
        if start is not None:
            self.set_demo_start(start)
        self.placed, self.mirrored = self.demo_start, False

    def build(self, env, rng):
        super().build(env, rng)
        self.placed, last = self.demo_start, len(self.demo) - 1
        if self.placed < last and rng.random() < self.spread:
            self.placed = int(rng.integers(self.placed + 1, last + 1))
        self.mirrored = bool(rng.random() < 0.5)
        self.demo.place(env, self.walls[0], self.ways[0], self.placed, self.mirrored)

    def info(self, env):
        return {"demo_start": self.placed}

    def demo_points(self):
        return len(self.demo)

    def set_demo_start(self, index, spread=None):
        self.demo_start = min(max(int(index), 0), len(self.demo) - 1)
        if spread is not None:
            self.spread = spread


TASKS = {
    "reach": ReachTask, "jump": JumpTask, "mine": MineTask, "parkour": ParkourTask, "climb": ClimbTask,
    "chain": ChainTask,
    "neos": partial(ChainTask, jumps=(1, 2), neo=1.0),      # neos only: one or two walls in a row
    "mix": partial(MixTask, ("chain", "neos")),             # an episode of one or the other
    "combo": partial(ChainTask, neo=0.3),                   # jumps and neos in one course
    # The same with 3-block walls as well. A 3-block neo cannot be made from a
    # standstill at the wall: it needs a run-up and two jumps in a row.
    "neos3": partial(ChainTask, jumps=(1, 2), neo=1.0, neo_len=(1, 2, 3)),
    "combo3": partial(ChainTask, neo=0.3, neo_len=(1, 2, 3)),
    "neo3only": partial(ChainTask, jumps=1, neo=1.0, neo_len=(3,)),     # the pad, one 3-block neo, the diamond
    "neo3back": NeoBackTask,                                # that course, started from a point of a recorded run
    # The 3-block neo alone, mostly from the demo and a quarter from the pad
    "neo3spec": partial(MixTask, ("neo3back", "neo3only"), (0.75, 0.25)),
    # Training mix for the 3-block neo: half the episodes practise it from the demo
    "mixback": partial(MixTask, ("chain", "neos3", "neo3back"), (0.25, 0.25, 0.5)),
    "neo": NeoTask, "neo2": partial(NeoTask, neo=2), "neo3": partial(NeoTask, neo=3, length=15),
    "neo3short": partial(NeoTask, neo=3, length=10),     # the original 3-block run-up
}


def make_task(task, **kwargs):
    if isinstance(task, Task):
        return task
    return TASKS[task](**kwargs)
