"""Tasks for MinecraftEnv: world layout, reward and end condition.

A task decides these things and nothing else:
    build(env, rng)   lay out the blocks, place the player, choose the goal
    potential(env)    "how close to done" score used for reward shaping
    finished(env)     True once the task has been achieved
    update(env)       optional, runs after every game tick (ChainTask uses it
                      to move on to the next waypoint)

The reward each decision is
    -step_penalty + gamma * potential(s') - potential(s)
plus success_reward on success or -death_penalty on death, and less damage_penalty
for each health point lost to a fall. The shaping term is skipped on the final step.

To add a task (parkour, bridging, ...), subclass Task and add it to TASKS.
"""

from __future__ import annotations

import heapq
import math
from functools import partial

from .mc_env import AIR, DIAMOND, LAVA, STONE


class Task:
    step_penalty = 0.01
    success_reward = 10.0
    death_penalty = 5.0
    damage_penalty = death_penalty / 20      # for each health point lost to a fall: losing all 20 costs what dying does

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
    neo_run    lengths the run-up is drawn from: path blocks between the platform and
               the wall (default: 4 only). With 1, the wall stands one block from the
               platform, and the way round it can start on the platform itself.
    neo_land   lengths the landing strip is drawn from (default: 4 only)
    neo_spot   where on the landing the waypoint is. "middle": the middle of the strip
               (with 4 blocks, the line between the second and third). "any": the
               middle of one of its blocks, drawn at random, as a planner that names
               blocks would give it.
    diag       chance that a jump is diagonal: the next platform is off to one
               side with no overlap, so the player jumps corner to corner
               (see jump_between for how far)
    stack      chance that a diagonal jump has a stack of two blocks in the
               way: beside the corner the player takes off from, on the side
               the landing is on. Seen from above (A take-off, N stack, B landing):

                       B
                   .
                   A N

               The straight line from the middle of A to B is blocked; a
               straight jump from A's far side, or one that sets off forward
               and lets the stack go by, is not. Only jumps that go further
               forward than sideways get one: checked in the simulator, those
               always leave a straight jump with room to spare.
    dneo       chance that a link is a diagonal neo: a walkway two blocks wide
               that runs on from the platform as steps, each one block further
               along and one block to the side, with a stack of two on one
               block of a step. Seen from above (# walkway, N stack):

                         # #
                       # #          the next waypoint is the last step
                     N #
                   # #
                 # #
                 platform

               The steps join corner to corner past the stack, and a player
               is wider than that, so it has to hop round the stack's corner
               over the lava. The stack is on either block of its step: on the
               one further along the diagonal (as drawn) the hop is on the way
               out of the step, on the other it is on the way in.
    touch_distance  how close (seen from above, to the diamond's middle) counts
               as reaching it. Right up against it is 0.8.
    wall_margin  fewest blocks of world between a neo's wall and the world's
               edge. Outside the world is air to fall through, but the block
               grid shows it as solid, so a wall near the edge looks shut in
               on that side. The 3-block neo, which swings wide of its wall,
               was never set up for with the edge 4 blocks away or nearer.
    """

    RUNWAY = 4          # free path blocks before a neo's wall, and after it (as in NeoTask)
    WALL_HEIGHT = 3
    STACK_HEIGHT = 2    # blocks stacked on the block beside a take-off (see `stack`)

    def __init__(self, jumps=(3, 6), sizes=(1, 2), gap_up=2, gap_flat=3, gap_down=3, turns=True, skip=0.0,
                 neo=0.0, neo_len=(1, 2), diag=0.0, stack=0.0, dneo=0.0, touch_distance=1.3, wall_margin=0,
                 neo_run=None, neo_land=None, neo_spot="middle"):
        self.jumps = (jumps, jumps) if isinstance(jumps, int) else tuple(jumps)
        self.sizes = tuple(sizes)
        self.max_gap = {1: gap_up, 0: gap_flat, -1: gap_down}
        self.turns, self.skip = turns, skip
        self.neo, self.neo_len, self.diag, self.stack, self.dneo = neo, tuple(neo_len), diag, stack, dneo
        self.touch_distance, self.wall_margin = touch_distance, wall_margin
        self.neo_run = tuple(neo_run) if neo_run else (self.RUNWAY,)
        self.neo_land = tuple(neo_land) if neo_land else (self.RUNWAY,)
        self.neo_spot = neo_spot

    def _layout(self, env, rng):
        """Pick the course. Boxes are (x0, x1, z0, z1, y), ends included, y the
        height of the block. Returns None if the chain leaves the world or
        runs into itself, so the caller tries again; otherwise a dict with
            pads     where the player stands: the start pad, then one per link
            stacks   the block each stack stands on, as (x, y, z), and the link it belongs to
            kinds    "start", then "jump" or "neo" for each link
            paths    the whole strip of each neo (run-up, under the wall, landing),
                     and every step of each diagonal neo
            stairs   for each diagonal neo: (link, its steps in order, which step has the stack)
            walls    the path blocks each wall stands on
            ways     the direction each neo runs in, as (dx, dz)
            diamond  the diamond's block"""
        X, Y, Z = env.size
        top = Y - 2 if self.neo == 0 else Y - 1 - self.WALL_HEIGHT     # highest block a platform may be
        jumps = int(rng.integers(self.jumps[0], self.jumps[1] + 1))
        x0, z0 = int(rng.integers(1, X - 4)), int(rng.integers(1, Z - 4))
        y = int(rng.integers(0, top + 1))
        pads, kinds, paths, walls, ways = [(x0, x0 + 2, z0, z0 + 2, y)], ["start"], [], [], []
        stacks, stairs = [], []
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
            stack, run = None, None
            px0, px1, pz0, pz1, _ = pads[-1]
            along = (px0, px1) if d[0] else (pz0, pz1)       # previous extent along the way we are going
            across = (pz0, pz1) if d[0] else (px0, px1)      # and sideways to it
            forward = d[0] + d[1] > 0

            if self.dneo and y + self.STACK_HEIGHT <= Y - 1 and rng.random() < self.dneo:
                # Steps joined onto the previous platform: one or two, the one with the stack, one or two more
                before, after = int(rng.integers(1, 3)), int(rng.integers(1, 3))
                turn = 1 if rng.random() < 0.5 else -1               # which side the steps move off to
                c = across[0] + int(rng.integers(across[1] - across[0] + 1))
                steps = []
                for i in range(before + 1 + after + (1 if last else 0)):     # the diamond gets a step of its own
                    a = along[1] + 1 + i if forward else along[0] - 1 - i
                    lo = min(c + i * turn, c + (i + 1) * turn)
                    steps.append((a, a, lo, lo + 1, y) if d[0] else (lo, lo + 1, a, a, y))

                def block(i, lead):                                  # one block of step i: the one further along the diagonal, or the other
                    a = along[1] + 1 + i if forward else along[0] - 1 - i
                    b = c + (i + 1) * turn if lead else c + i * turn
                    return (a, a, b, b, y) if d[0] else (b, b, a, a, y)

                stack = block(before, rng.random() < 0.5)
                pad = steps[before + after]
                ground = (min(b[0] for b in steps), max(b[1] for b in steps),
                          min(b[2] for b in steps), max(b[3] for b in steps), y)
                diamond = block(len(steps) - 1, True)
                diamond = (diamond[0], y + 1, diamond[2])
                kind, joined, wall = "dneo", True, None
            elif self.neo > 0 and rng.random() < self.neo:
                # A path joined straight onto the previous platform: run-up, wall, landing
                n = self.neo_len[int(rng.integers(len(self.neo_len)))]
                c = across[0] + int(rng.integers(across[1] - across[0] + 1))
                # a length is only drawn when there is a choice, so courses with the one default length stay as they were
                run = self.neo_run[int(rng.integers(len(self.neo_run)))] if len(self.neo_run) > 1 else self.neo_run[0]
                land = self.neo_land[int(rng.integers(len(self.neo_land)))] if len(self.neo_land) > 1 else self.neo_land[0]
                count = run + n + land + (1 if last else 0)                     # the diamond gets its own block
                cells = [along[1] + 1 + i if forward else along[0] - 1 - i for i in range(count)]

                def span(part):
                    return (min(part), max(part), c, c, y) if d[0] else (c, c, min(part), max(part), y)

                ground = span(cells)
                wall = span(cells[run:run + n])
                pad = span(cells[run + n:run + n + land])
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
                if self.diag and rng.random() < self.diag:
                    # Off to one side: `side` blocks of air across as well as `gap` along
                    ways_out = [(g, s) for g in range(1, 4) for s in range(g + 1)
                                if math.hypot(g, s) <= self.max_gap[rise] + CORNER]
                    gap, side = ways_out[int(rng.integers(len(ways_out)))]
                    if forward:
                        a0 = along[1] + gap + 1
                        a1 = a0 + length - 1
                    else:
                        a1 = along[0] - gap - 1
                        a0 = a1 - length + 1
                    plus = rng.random() < 0.5
                    c0 = across[1] + 1 + side if plus else across[0] - side - width
                    if self.stack and gap > side >= 1 and pads[-1][4] + 2 <= Y - 1 and rng.random() < self.stack:
                        sa = along[1] if forward else along[0]           # level with the take-off edge,
                        sc = across[1] + 1 if plus else across[0] - 1    # one block out on the landing's side
                        stack = (sa, sa, sc, sc, pads[-1][4]) if d[0] else (sc, sc, sa, sa, pads[-1][4])
                else:
                    spare = (across[1] - across[0] + 1) - width  # slide sideways, keeping the two in line
                    shift = int(rng.integers(0, abs(spare) + 1)) * (1 if spare >= 0 else -1)
                    c0 = across[0] + shift
                c1 = c0 + width - 1
                ground = pad = (a0, a1, c0, c1, y) if d[0] else (c0, c1, a0, a1, y)
                diamond = (pad[0] + 1, y + 1, pad[2] + 1)
                kind, joined, wall = "jump", False, None

            if not (1 <= ground[0] and ground[1] <= X - 2 and 1 <= ground[2] and ground[3] <= Z - 2):
                return None
            if wall is not None and min(wall[0], X - 1 - wall[1], wall[2], Z - 1 - wall[3]) < self.wall_margin:
                return None
            # At least one block clear of everything else. A neo's path joins
            # the platform it starts from, but nothing may come within two
            # blocks of a wall: the way round it has to be over open lava.
            for i, other in enumerate(taken):
                if touches(ground, other) and not (joined and i == len(taken) - 1):
                    return None
            if any(touches(ground, w, clear=2) for w in walls):
                return None
            # (with a run-up of 1 the wall is that close to the platform its path starts from, which is allowed)
            clear_of = taken[:-1] if run == 1 and kinds[-1] in ("start", "jump") else taken
            if wall is not None and any(touches(wall, other, clear=2) for other in clear_of):
                return None
            # A stack stands against the platform it belongs to and clear of everything else
            if any(touches(ground, other) for other, _ in stacks):
                return None
            if stack is not None:
                if not (1 <= stack[0] <= X - 2 and 1 <= stack[2] <= Z - 2):
                    return None
                if any(touches(stack, other) for other in taken[:-1]) or any(touches(stack, w, clear=2) for w in walls):
                    return None
                stacks.append((stack, k))
            pads.append(pad)
            kinds.append(kind)
            taken.append(ground)
            if kind == "neo":
                paths.append(ground)
                walls.append(wall)
                ways.append(d)
            elif kind == "dneo":
                paths.extend(steps)
                stairs.append((k, steps, before))
        return {"pads": pads, "kinds": kinds, "paths": paths, "walls": walls, "ways": ways, "diamond": diamond,
                "stacks": [((box[0], box[4], box[2]), k) for box, k in stacks], "stairs": stairs}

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
        self.stacks, self.stairs = course["stacks"], course["stairs"]
        for (x, y, z), _ in self.stacks:
            env.fill(x, x + 1, y, y + 1 + self.STACK_HEIGHT, z, z + 1, STONE)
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

        def spot(k):
            x0, x1, z0, z1, y = pads[k]
            if self.neo_spot == "any" and self.kinds[k] == "neo":
                return (int(rng.integers(x0, x1 + 1)) + 0.5, y + 1.0, int(rng.integers(z0, z1 + 1)) + 0.5)
            return ((x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2)

        env.waypoints = [spot(k) for k in kept]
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


CORNER = 0.25       # how much further a diagonal jump reaches than a straight one: see jump_between


def jump_between(a, b, max_gap):
    """The jump from platform a to platform b, or None if there is none
    inside the sizes training uses. Platforms are (x0, x1, z0, z1, y).
    max_gap maps the rise (-1, 0, 1) to the widest gap allowed.

    A straight jump crosses air along one axis while the two platforms overlap
    along the other. A diagonal jump crosses air along one axis and the two do
    not overlap along the other: the player goes corner to corner. In the
    simulator a diagonal jump is about as hard as a straight one whose gap is
    the corner-to-corner distance, less a little, because at a corner the
    player can stand out over the edge both ways. So a diagonal is allowed up
    to max_gap + CORNER from corner to corner.

    Returns what describes the jump:
        gap, rise     blocks of air crossed along the longer way, and blocks climbed
        side          blocks of air crossed the other way (0 for a straight jump)
        overlap       how many blocks wide the two line up (0 for a diagonal)
        reach         distance from edge to edge, or corner to corner
        land_along    length of the landing in the direction of the jump
        land_across   its width
        from_along    length of the take-off platform in that direction (the run-up)"""
    rise = b[4] - a[4]
    if rise not in max_gap:
        return None
    sx = max(b[0] - a[1], a[0] - b[1]) - 1          # air along x; negative: they overlap by that many blocks
    sz = max(b[2] - a[3], a[2] - b[3]) - 1
    if max(sx, sz) < 1:
        return None
    along = 0 if sx >= sz else 2
    gap, side = max(sx, sz), min(sx, sz)
    if side < 0:
        overlap, side, reach = -side, 0, float(gap)
        if gap > max_gap[rise]:
            return None
    else:
        overlap, reach = 0, math.hypot(gap, side)
        if reach > max_gap[rise] + CORNER:
            return None
    across = 2 - along
    return {"gap": gap, "rise": rise, "side": side, "overlap": overlap, "reach": reach,
            "land_along": b[along + 1] - b[along] + 1, "land_across": b[across + 1] - b[across] + 1,
            "from_along": a[along + 1] - a[along] + 1}


class SprawlTask(ChainTask):
    """Platforms spread out so that there is more than one way to the
    diamond: a course for a planner to choose a route on.

    The course runs in rows away from the start pad. A row holds one to
    `width` platforms side by side. From any platform the player can jump
    straight ahead to one in the next row that lines up with it, sideways to
    a neighbour in its own row, and sometimes past a row. A row with a single
    platform is a bottleneck: every route goes through it.

    Some rows are a neo instead: a path with a wall on it, running on from one
    platform of the row before. That is a bottleneck too, unless (with chance
    `bypass`) a lane of small platforms runs alongside it, from the platform
    the neo starts on to its landing, so that the wall can be avoided.

    Which platforms the player is sent over is the route. `router` chooses it:
    a function (task, platform index) -> list of platform indices ending at
    the last one, or None for the route the course was built around (the
    spine: from the last pad back through the platform each one was placed
    ahead of or beside, so every move on it is a straight jump or a neo). Waypoints, the shaping and the end
    condition then work as in ChainTask, along that route. With a router, the
    route is planned again whenever the player lands on a platform that is
    not the next one on it.

    Left on the task after build(), for a planner:
        nodes   every platform, (x0, x1, z0, z1, y); 0 is the start pad
        edges   edges[a][b] = ("jump", what jump_between returns) or ("neo", wall length);
                jumps are found between every pair of platforms, straight and diagonal
        goal_node, spine, route
        at      the platform the player last stood on
        came    the direction (dx, dz) it got there in, None before its first move

    router   see above; "random" for a different route each time (for training:
             the player is sent over every kind of move, not only good routes)
    off_route  taken off the reward each time the player lands on a platform
             other than the one it was sent to, also one further along its
             route. The shaping cannot say this: it only measures the distance
             left, so a shortcut that works looks like plain progress.
    rows     rows after the start pad, counting the last one, or (fewest, most)
    width    most platforms in a row
    narrow   chance that a row is a single platform
    hard     chance that a platform is as far away as jumps go, and 1x1
    neo      chance that a row is a neo
    bypass   chance that a neo has a lane of jumps beside it
    band     how far to either side of the start pad's middle platforms are placed
    from_blocks  forget the generator's platforms once the course is built, and
             use what blockplan.read() finds in the blocks: surfaces for nodes,
             candidate moves for edges (no kinds, and not all of them possible)
    start_anywhere  chance that the episode starts standing on some other platform
             the diamond can be reached from, not on the start pad (for training:
             a route is several moves and a miss ends it, so the later moves of a
             route get less practice than the first, and every route would begin
             with a move off the big start pad)
    """

    def __init__(self, rows=(4, 6), width=3, narrow=0.3, hard=0.3, neo=0.2, bypass=0.6, band=6, router=None,
                 off_route=0.0, start_anywhere=0.0, from_blocks=False, **kwargs):
        kwargs.setdefault("neo_len", (1, 2))
        super().__init__(neo=neo, **kwargs)
        self.start_anywhere, self.from_blocks = start_anywhere, from_blocks
        self.rows = (rows, rows) if isinstance(rows, int) else tuple(rows)
        self.width, self.narrow, self.hard, self.bypass, self.band = width, narrow, hard, bypass, band
        self.router = self.random_route if router == "random" else router
        self.off_route = off_route

    def _layout(self, env, rng):
        """Lay the course out along u (away from the start) and v (sideways),
        then turn it one of eight ways into the world. None if it does not fit."""
        X, Y, Z = env.size
        S = min(X, Z)
        top = Y - 2 if self.neo == 0 else Y - 1 - self.WALL_HEIGHT
        R = self.RUNWAY
        y = int(rng.integers(0, top + 1))
        c = int(rng.integers(S // 2 - 2, S // 2 + 3))
        boxes, neos = [(1, 3, c - 1, c + 1, y)], {}          # neos: landing -> (platform it starts from, wall, whole path)
        prev, built_from = [0], {}                           # built_from: the platform each one was placed after
        rows = int(rng.integers(self.rows[0], self.rows[1] + 1))

        def touches(a, b, clear=1):
            return (a[0] <= b[1] + clear and b[0] <= a[1] + clear
                    and a[2] <= b[3] + clear and b[2] <= a[3] + clear)

        for r in range(1, rows + 1):
            last = r == rows
            p = prev[int(rng.integers(len(prev)))]
            pu0, pu1, pv0, pv1, py = boxes[p]
            if not last and rng.random() < self.neo:
                n = self.neo_len[int(rng.integers(len(self.neo_len)))]
                c0 = pv0 + int(rng.integers(pv1 - pv0 + 1))
                wall = (pu1 + 1 + R, pu1 + R + n, c0, c0, py)
                landing = (pu1 + 1 + R + n, pu1 + 2 * R + n, c0, c0, py)
                neos[len(boxes)] = (p, wall, (pu1 + 1, pu1 + 2 * R + n, c0, c0, py))
                built_from[len(boxes)] = p
                row = [len(boxes)]
                boxes.append(landing)
                # A lane beside it: small platforms three or four blocks to one side, the first a
                # sideways jump from the end of p and the last a sideways jump from the landing.
                # Two clear blocks are left next to the wall, so the neo is as open as without it.
                if rng.random() < self.bypass:
                    v = c0 + (3 + int(rng.integers(2))) * (1 if rng.random() < 0.5 else -1)

                    def height(of):                          # within a block of the last one and of the path
                        hs = list(range(max(py - 1, of - 1, 0), min(py + 1, of + 1, top) + 1))
                        return hs[int(rng.integers(len(hs)))]

                    lane = [(pu1, pu1, v, v, height(py))]
                    while lane[-1][1] < landing[0] + 1:      # until it is beside the landing
                        gap, length = int(rng.integers(1, 3)), int(rng.integers(1, 3))
                        end = lane[-1][1]
                        lane.append((end + 1 + gap, end + gap + length, v, v, height(lane[-1][4])))
                    chain = [boxes[p]] + lane + [landing]
                    if (all(jump_between(a, b, self.max_gap) for a, b in zip(chain, chain[1:]))
                            and not any(touches(a, b) for a in lane for b in boxes[:-1])):
                        for box in lane:
                            built_from[len(boxes)] = p if box is lane[0] else len(boxes) - 1
                            boxes.append(box)
                        row.append(len(boxes) - 1)
                prev = row
                continue

            # A row of jumps. The first platform is ahead of p; the others are each ahead of
            # another platform of the row before, so that lanes carry on forward, or failing
            # that beside a platform already in the row. Each draws its own difficulty, so
            # that the ways through a wide row are not all as hard as each other.
            def size(hard):
                return 1 if hard else self.sizes[int(rng.integers(len(self.sizes)))]

            def ahead_of(i):
                """A platform of this row in line with platform i of the row before."""
                bu0, bu1, bv0, bv1, by = boxes[i]
                hard = rng.random() < self.hard
                rises = [d for d in (-1, 0, 1) if 0 <= by + d <= top]
                rise = rises[int(rng.integers(len(rises)))]
                gap = self.max_gap[rise] if hard else min(int(rng.integers(1, 3)), self.max_gap[rise])
                length, width = (3, 3) if last else (size(hard), size(hard))
                spare = (bv1 - bv0 + 1) - width              # slide sideways, keeping the two in line
                v0 = bv0 + int(rng.integers(0, abs(spare) + 1)) * (1 if spare >= 0 else -1)
                u0 = bu1 + 1 + gap
                return (u0, u0 + length - 1, v0, v0 + width - 1, by + rise)

            first = ahead_of(p)
            built_from[len(boxes)] = p
            row = [len(boxes)]
            boxes.append(first)
            if not last and self.width > 1 and rng.random() >= self.narrow:
                rest = [i for i in prev if i != p]
                for k in range(int(rng.integers(1, self.width))):
                    for attempt in range(8):                 # a few tries to find a free spot in the row
                        if k < len(rest):
                            after = rest[k]
                            box = ahead_of(after)
                        elif attempt < 4:                    # a second platform in line with one from the row before
                            after = prev[int(rng.integers(len(prev)))]
                            box = ahead_of(after)
                        else:                                # a sideways jump of 1 or 2 from a platform in the row
                            after = row[int(rng.integers(len(row)))]
                            m = boxes[after]
                            hard = rng.random() < self.hard
                            length, width, side = size(hard), size(hard), int(rng.integers(1, 3))
                            v0 = m[3] + 1 + side if rng.random() < 0.5 else m[2] - side - width
                            box = (m[0], m[0] + length - 1, v0, v0 + width - 1, min(max(m[4] + int(rng.integers(-1, 2)), 0), top))
                        if (abs((box[2] + box[3]) / 2 - c) <= self.band
                                and not any(touches(box, boxes[i]) for i in row)):
                            built_from[len(boxes)] = after
                            row.append(len(boxes))
                            boxes.append(box)
                            break
            prev = row

        # Everything inside the world, and at least one block clear of everything else. A neo's
        # path joins the platform it starts from; nothing else comes within two blocks of a wall.
        ground = [neos[i][2] if i in neos else b for i, b in enumerate(boxes)]
        for i, g in enumerate(ground):
            if not (1 <= g[0] and g[1] <= S - 2 and 1 <= g[2] and g[3] <= S - 2):
                return None
            for j in range(i):
                joined = (i in neos and neos[i][0] == j) or (j in neos and neos[j][0] == i)
                if touches(g, ground[j]) and not joined:
                    return None
        for i, (_, wall, _) in neos.items():
            if any(touches(g, wall, clear=2) for j, g in enumerate(ground) if j != i):
                return None

        # The spine: back from the last pad through the platform each one was placed after
        spine = [len(boxes) - 1]
        while spine[-1] != 0:
            spine.append(built_from[spine[-1]])
        spine.reverse()

        fu, fv, swap = (bool(rng.integers(2)) for _ in range(3))

        def turn(box):
            u0, u1, v0, v1, by = box
            if fu:
                u0, u1 = S - 1 - u1, S - 1 - u0
            if fv:
                v0, v1 = S - 1 - v1, S - 1 - v0
            return (v0, v1, u0, u1, by) if swap else (u0, u1, v0, v1, by)

        way = (0, -1 if fu else 1) if swap else (-1 if fu else 1, 0)
        nodes = [turn(b) for b in boxes]
        edges = {i: {} for i in range(len(nodes))}
        for a in range(len(nodes)):
            for b in range(len(nodes)):
                jump = jump_between(nodes[a], nodes[b], self.max_gap) if a != b else None
                if jump:
                    edges[a][b] = ("jump", jump)
        for i, (parent, wall, _) in neos.items():
            edges[parent][i] = ("neo", wall[1] - wall[0] + 1)
        if any(b not in edges[a] for a, b in zip(spine, spine[1:])):
            return None
        end = nodes[spine[-1]]
        return {"nodes": nodes, "edges": edges, "spine": spine,
                "neos": {i: (parent, turn(wall), turn(path)) for i, (parent, wall, path) in neos.items()},
                "way": way, "diamond": (end[0] + 1, end[4] + 1, end[2] + 1)}

    def build(self, env, rng):
        X, _, Z = env.size
        course = None
        while course is None:
            course = self._layout(env, rng)
        self.nodes, self.edges, self.spine = course["nodes"], course["edges"], course["spine"]
        self.neo_of, self.way, self.goal_node = course["neos"], course["way"], course["spine"][-1]
        self.neo_way = course.get("ways", {})                 # landing -> the way its neo runs, where that is not self.way
        # Where standing counts as being on each platform: its own blocks, and the run-up of a neo that starts from it
        self.areas = [[box] for box in self.nodes]
        for landing, (parent, wall, path) in self.neo_of.items():
            way = self.neo_way.get(landing, self.way)
            along = 0 if way[0] else 2                        # the path up to the wall
            run_up = list(path)
            if way[0] + way[1] > 0:
                run_up[along + 1] = wall[along] - 1
            else:
                run_up[along] = wall[along + 1] + 1
            self.areas[parent].append(tuple(run_up))

        env.fill(0, X, 0, 1, 0, Z, LAVA)
        for x0, x1, z0, z1, y in self.nodes + [path for _, _, path in self.neo_of.values()]:
            env.fill(x0, x1 + 1, y, y + 1, z0, z1 + 1, STONE)
        for _, (x0, x1, z0, z1, y), _ in self.neo_of.values():
            env.fill(x0, x1 + 1, y + 1, y + 1 + self.WALL_HEIGHT, z0, z1 + 1, STONE)
        env.blocks[course["diamond"]] = DIAMOND
        env.goal = course["diamond"]
        self.blocks = env.blocks
        if self.from_blocks:
            self._read_blocks()
        start = 0
        if self.start_anywhere and rng.random() < self.start_anywhere:
            leads = {self.goal_node}                          # the platforms the diamond can be reached from
            queue = [self.goal_node]
            for b in queue:
                for a in self.edges:
                    if b in self.edges[a] and a not in leads:
                        leads.add(a)
                        queue.append(a)
            others = sorted(leads - {self.goal_node})
            start = others[int(rng.integers(len(others)))]
        x0, x1, z0, z1, y = self.nodes[start]
        env.pos = [(x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2]
        env.yaw = float(rng.uniform(-180, 180))

        self.at, self.came = start, None
        self.strays, self._fine, self._rng = 0, 0.0, rng
        route = self.router(self, start) if self.router else None
        self._set_route(env, route or (self.spine if start == 0 else self._fewest(start)))

    def _read_blocks(self):
        """Replace the generator's platforms and moves with those read from
        the blocks. The surface holding the start pad becomes node 0; the
        spine is the generator's, in surfaces."""
        import blockplan
        surfaces, edges = blockplan.read(self.blocks)

        def holding(box):
            x0, _, z0, _, y = box
            return next(i for i, boxes in enumerate(surfaces)
                        if any(b[4] == y and b[0] <= x0 <= b[1] and b[2] <= z0 <= b[3] for b in boxes))

        first = holding(self.nodes[0])
        swap = {0: first, first: 0}
        order = [swap.get(i, i) for i in range(len(surfaces))]             # new index -> index in what read() gave
        new = {old: i for i, old in enumerate(order)}
        spine = [new[holding(self.nodes[i])] for i in self.spine]
        self.spine = [n for k, n in enumerate(spine) if k == 0 or n != spine[k - 1]]
        self.goal_node = self.spine[-1]
        self.areas = [list(surfaces[old]) for old in order]
        self.nodes = [boxes[0] for boxes in self.areas]
        self.edges = {new[a]: {new[b]: move for b, move in out.items()} for a, out in edges.items()}
        self.neo_of, self.neo_way = {}, {}
        assert all(b in self.edges[a] for a, b in zip(self.spine, self.spine[1:]))

    def _fewest(self, here):
        """The route with the fewest moves from platform `here` to the last pad."""
        back, queue = {here: None}, [here]
        for a in queue:
            for b in self.edges[a]:
                if b not in back:
                    back[b] = a
                    queue.append(b)
        route = [self.goal_node]
        while back[route[-1]] is not None:
            route.append(back[route[-1]])
        return route[::-1]

    def _set_route(self, env, route):
        """Send the player along these platforms: the first is where it is now."""
        self.route = list(route)
        self.pads = [self.nodes[i] for i in route]
        self.kinds = ["start"] + [self.edges[a][b][0] for a, b in zip(route, route[1:])]
        on_route = [b for a, b in zip(route, route[1:]) if self.edges[a][b][0] == "neo"]
        self.walls = [self.neo_of[b][1] for b in on_route]
        self.ways = [self.neo_way.get(b, self.way) for b in on_route]
        self._targets = self.pads[1:]
        env.waypoints = [((x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2) for x0, x1, z0, z1, y in self._targets]
        gx, gy, gz = env.goal
        env.waypoints.append((gx + 0.5, float(gy), gz + 0.5))
        env.waypoint_index = 0
        self._rest = [0.0] * len(env.waypoints)
        for i in range(len(env.waypoints) - 2, -1, -1):
            self._rest[i] = self._rest[i + 1] + math.dist(env.waypoints[i], env.waypoints[i + 1])
        self._base = max(self._far(env), math.dist(env.pos, env.waypoints[0]) + self._rest[0] + 1.0)

    def node_under(self, env):
        """The platform the player is standing on, or None."""
        for i, areas in enumerate(self.areas):
            if any(self._standing_on(env, box) for box in areas):
                return i
        return None

    def heading(self, a, b):
        """The direction of the move from platform a to platform b: (dx, dz),
        each -1, 0 or 1. Both are set for a jump with air to cross both ways."""
        if self.edges[a].get(b, ("", 0))[0] == "neo":
            return self.neo_way.get(b, self.way)
        (ax0, ax1, az0, az1, _), (bx0, bx1, bz0, bz1, _) = self.nodes[a], self.nodes[b]
        sx, sz = max(bx0 - ax1, ax0 - bx1) - 1, max(bz0 - az1, az0 - bz1) - 1      # air along each axis
        dx, dz = (1 if bx0 > ax0 else -1), (1 if bz0 > az0 else -1)
        if sx >= 1 and sz >= 1:                                # a diagonal: both at once
            return (dx, dz)
        return (dx, 0) if sx >= sz else (0, dz)

    def random_route(self, task, here):
        """Router: a route drawn at random, by giving every move a random
        price and taking the cheapest way to the last pad (Dijkstra)."""
        price = {a: {b: self._rng.exponential() for b in self.edges[a]} for a in self.edges}
        best, back, queue = {here: 0.0}, {here: None}, [(0.0, here)]
        while queue:
            total, a = heapq.heappop(queue)
            if total > best[a]:
                continue
            if a == self.goal_node:
                route = [a]
                while back[route[-1]] is not None:
                    route.append(back[route[-1]])
                return route[::-1]
            for b, cost in price[a].items():
                if total + cost < best.get(b, math.inf):
                    best[b], back[b] = total + cost, a
                    heapq.heappush(queue, (total + cost, b))
        return None

    def outcome(self, env):
        terminated, success, bonus = super().outcome(env)
        fine, self._fine = self._fine, 0.0
        return terminated, success, bonus - fine

    def info(self, env):
        return {"strays": self.strays}

    def update(self, env):
        k = env.waypoint_index + 1
        sent_to = self.route[k] if k < len(self.route) else None
        super().update(env)
        here = self.node_under(env)
        if here is None or here == self.at:
            return
        self.at, self.came = here, self.heading(self.at, here)
        if sent_to is not None and here != sent_to:           # landed somewhere it was not sent
            self.strays += 1
            self._fine += self.off_route
        if self.finished(env) or self.router is None:
            return
        if self.route[min(env.waypoint_index, len(self.route) - 1)] != here:   # not where the route said to land
            route = self.router(self, here)
            if route:
                self._set_route(env, route)


class ScatterTask(SprawlTask):
    """Platforms scattered over the whole world, with no rows and no main
    line: the ways to the diamond fan out from the start pad, part, cross and
    end in dead ends. A course for a planner to choose a route on, and for
    the player to be sent over in any direction.

    The course is grown. Starting from the start pad alone, a platform already
    placed is picked, and a new one is put one move away from it, in any of
    the four directions or the four diagonals: a straight jump, a diagonal
    jump, or a neo (a path with a wall on it running on from the platform, the
    far end of the path being the new platform). Half the time the platform
    picked is one of the last three placed, so that arms reach out across the
    world; otherwise it is any of them, so that arms branch. The pad with the
    diamond is then put one jump beyond one of the platforms farthest from
    the start.

    Jumps are found between every pair of platforms afterwards, as in
    SprawlTask, so platforms grown along different arms that end up near each
    other are joined, and that is where the second and third ways come from.
    Few courses grown this way have two routes with no platform in common:
    nearly always some platform is on every route. So (with two_ways) more
    platforms are then added, each a jump on toward the last pad from one
    that can be reached without the shortest route's platforms, until a
    second route joins up. A course is thrown away if that fails, or if the
    diamond is too near.

    The spine is the way the last pad was grown: back from it through the
    platform each one was placed from.

    platforms  how many are placed between the start pad and the last, or (fewest, most),
               before any added for the second route
    hard       chance that a platform is 1x1 (and as far away as jumps go, if straight on)
    neo        chance that a move grown is a neo
    diag       chance that a jump grown is a diagonal
    span       least distance from the start pad to the last pad, in blocks
    min_moves  least moves on the shortest route
    two_ways   whether two routes with no platform in common are required
    Other arguments as for SprawlTask (router, off_route) and ChainTask.
    """

    # Blocks kept between a neo's wall and the edge of the world. The policy is shown
    # everything past the edge as solid, so a wall near it looks shut in on that side.
    WALL_MARGIN = 4

    def __init__(self, platforms=(12, 18), hard=0.3, neo=0.1, diag=0.3, span=14, min_moves=4, two_ways=True, **kwargs):
        super().__init__(hard=hard, neo=neo, diag=diag, **kwargs)
        self.platforms = (platforms, platforms) if isinstance(platforms, int) else tuple(platforms)
        self.span, self.min_moves, self.two_ways = span, min_moves, two_ways

    def _layout(self, env, rng):
        X, Y, Z = env.size
        S = min(X, Z)
        top = Y - 2 if self.neo == 0 else Y - 1 - self.WALL_HEIGHT
        R, E = self.RUNWAY, self.WALL_MARGIN

        def pick(seq):
            return seq[int(rng.integers(len(seq)))]

        def rot(box, k):
            """The box after k quarter turns of the frame. A move is always
            laid out toward +u; the turn decides which way that is."""
            u0, u1, v0, v1, by = box
            for _ in range(k % 4):
                u0, u1, v0, v1 = -v1, -v0, u0, u1
            return (u0, u1, v0, v1, by)

        FACING = [(1, 0), (0, -1), (-1, 0), (0, 1)]          # the way that k turns bring round to +u

        def touches(a, b, clear=1):
            return (a[0] <= b[1] + clear and b[0] <= a[1] + clear
                    and a[2] <= b[3] + clear and b[2] <= a[3] + clear)

        c = int(rng.integers(3, S - 3))
        boxes = [(1, 3, c - 1, c + 1, int(rng.integers(0, top + 1)))]
        ground = [boxes[0]]                                  # the blocks each one stands on: for a neo's landing, its whole path
        walls, neos, ways, built_from = [], {}, {}, {}

        def free(g, wall=None, joined=None):
            """Inside the world, a block clear of everything (but the platform
            a neo's path joins), and nothing within two blocks of a wall."""
            if not (1 <= g[0] and g[1] <= S - 2 and 1 <= g[2] and g[3] <= S - 2):
                return False
            for j, other in enumerate(ground):
                if (j != joined and touches(g, other)) or (wall is not None and touches(other, wall, clear=2)):
                    return False
            return not any(touches(g, w, clear=2) for w in walls)

        def jump_from(p, k, size=None):
            """A platform one jump from platform p, toward FACING[k]."""
            bu0, bu1, bv0, bv1, by = rot(boxes[p], k)
            hard = size is None and rng.random() < self.hard
            rise = pick([d for d in (-1, 0, 1) if 0 <= by + d <= top])
            length, width = size or ((1, 1) if hard else (pick(self.sizes), pick(self.sizes)))
            if size is None and rng.random() < self.diag:    # corner to corner, on the +v side of this frame
                gap, v0 = int(rng.integers(1, 4)), bv1 + 1 + int(rng.integers(1, 4))
            else:                                            # straight on, the two lined up by at least a block
                gap = self.max_gap[rise] if hard else min(int(rng.integers(1, 3)), self.max_gap[rise])
                v0 = int(rng.integers(bv0 - width + 1, bv1 + 1))
            u0 = bu1 + 1 + gap
            box = rot((u0, u0 + length - 1, v0, v0 + width - 1, by + rise), -k)
            return box if jump_between(boxes[p], box, self.max_gap) and free(box) else None

        count = int(rng.integers(self.platforms[0], self.platforms[1] + 1))
        for _ in range(40 * count):
            if len(boxes) > count:
                break
            recent = rng.random() < 0.5
            p = len(boxes) - 1 - int(rng.integers(min(3, len(boxes)))) if recent else int(rng.integers(len(boxes)))
            k = int(rng.integers(4))
            if rng.random() < self.neo:
                bu0, bu1, bv0, bv1, by = rot(boxes[p], k)
                n = pick(self.neo_len)
                c0 = bv0 + int(rng.integers(bv1 - bv0 + 1))
                wall = rot((bu1 + 1 + R, bu1 + R + n, c0, c0, by), -k)
                path = rot((bu1 + 1, bu1 + 2 * R + n, c0, c0, by), -k)
                inside = E <= wall[0] and wall[1] <= S - 1 - E and E <= wall[2] and wall[3] <= S - 1 - E
                if inside and free(path, wall=wall, joined=p):
                    neos[len(boxes)], ways[len(boxes)], built_from[len(boxes)] = (p, wall, path), FACING[k], p
                    boxes.append(rot((bu1 + 1 + R + n, bu1 + 2 * R + n, c0, c0, by), -k))
                    ground.append(path)
                    walls.append(wall)
                continue
            box = jump_from(p, k)
            if box:
                built_from[len(boxes)] = p
                boxes.append(box)
                ground.append(box)
        if len(boxes) <= count:
            return None

        # The last pad: 3x3, a straight jump on from one of the platforms farthest from the start
        def far(i):
            return math.hypot((boxes[i][0] + boxes[i][1]) / 2 - 2, (boxes[i][2] + boxes[i][3]) / 2 - c)

        last = None
        for p in sorted(range(1, len(boxes)), key=far, reverse=True)[:4]:
            for _ in range(8):
                last = last or jump_from(p, int(rng.integers(4)), size=(3, 3))
            if last:
                break
        if last is None:
            return None
        goal = len(boxes)
        built_from[goal] = p
        boxes.append(last)
        ground.append(last)
        if far(goal) < self.span:
            return None
        spine = [goal]
        while spine[-1] != 0:
            spine.append(built_from[spine[-1]])
        spine.reverse()

        def through_wall(a, b):
            """Whether the straight line between the middles of two platforms passes a wall."""
            ax, az, bx, bz = (a[0] + a[1] + 1) / 2, (a[2] + a[3] + 1) / 2, (b[0] + b[1] + 1) / 2, (b[2] + b[3] + 1) / 2
            for step in range(13):
                u, v = ax + step / 12 * (bx - ax), az + step / 12 * (bz - az)
                if any(w[0] - 0.8 < u < w[1] + 1.8 and w[2] - 0.8 < v < w[3] + 1.8 for w in walls):
                    return True
            return False

        edges = {}

        def join(i):
            """The jumps between platform i and the ones joined before it."""
            edges[i] = {}
            for j in edges:
                for a, b in ((i, j), (j, i)):
                    jump = jump_between(boxes[a], boxes[b], self.max_gap) if a != b else None
                    if jump and not (walls and through_wall(boxes[a], boxes[b])):
                        edges[a][b] = ("jump", jump)

        for i in range(len(boxes)):
            join(i)
        for i, (parent, wall, _) in neos.items():
            edges[parent][i] = ("neo", max(wall[1] - wall[0], wall[3] - wall[2]) + 1)
        if any(b not in edges[a] for a, b in zip(spine, spine[1:])):
            return None

        def search(without=()):
            """The shortest route from the start pad to the last (None if
            there is none), and every platform that can be reached, when
            the platforms in `without` are not used."""
            back, queue = {0: None}, [0]
            for a in queue:
                for b in edges[a]:
                    if b not in back and b not in without:
                        back[b] = a
                        queue.append(b)
            if goal not in back:
                return None, queue
            route = [goal]
            while back[route[-1]] is not None:
                route.append(back[route[-1]])
            return route[::-1], queue

        # A second way. While every route found shares a platform with the shortest one, put
        # another platform a jump on toward the last pad from one that can be reached without
        # the shortest route's platforms: an arm growing round them, until it joins up.
        route, _ = search()
        for _ in range(60 if self.two_ways else 0):
            other, reached = search(without=route[1:-1])
            if other:
                break
            def left(i):                                      # blocks still to go to the last pad
                return math.hypot((boxes[i][0] + boxes[i][1] - last[0] - last[1]) / 2, (boxes[i][2] + boxes[i][3] - last[2] - last[3]) / 2)
            p = min((pick(reached) for _ in range(3)), key=left)
            du, dv = (last[0] + last[1] - boxes[p][0] - boxes[p][1]) / 2, (last[2] + last[3] - boxes[p][2] - boxes[p][3]) / 2
            box = jump_from(p, pick([k for k in range(4) if FACING[k][0] * du + FACING[k][1] * dv > 0]))
            if box:
                boxes.append(box)
                ground.append(box)
                join(len(boxes) - 1)
                route, _ = search()
        else:
            if self.two_ways:
                return None
        if len(route) - 1 < self.min_moves:
            return None

        fu, fv, swap = (bool(rng.integers(2)) for _ in range(3))

        def turn(box):
            u0, u1, v0, v1, by = box
            if fu:
                u0, u1 = S - 1 - u1, S - 1 - u0
            if fv:
                v0, v1 = S - 1 - v1, S - 1 - v0
            return (v0, v1, u0, u1, by) if swap else (u0, u1, v0, v1, by)

        def turn_way(way):
            du, dv = (-way[0] if fu else way[0]), (-way[1] if fv else way[1])
            return (dv, du) if swap else (du, dv)

        nodes = [turn(b) for b in boxes]
        end = nodes[goal]
        return {"nodes": nodes, "edges": edges, "spine": spine,
                "neos": {i: (parent, turn(wall), turn(path)) for i, (parent, wall, path) in neos.items()},
                "way": (1, 0), "ways": {i: turn_way(way) for i, way in ways.items()},
                "diamond": (end[0] + 1, end[4] + 1, end[2] + 1)}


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
        super().__init__(jumps=1, neo=1.0, neo_len=(self.demo.wall_len,), **{"wall_margin": 6, **kwargs})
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
        # demo_group: the curriculum wants every group to pass, not the average (see curriculum.py)
        return {"demo_start": self.placed, "demo_group": self.walls[0][4]}

    def demo_points(self):
        return len(self.demo)

    def set_demo_start(self, index, spread=None):
        self.demo_start = min(max(int(index), 0), len(self.demo) - 1)
        if spread is not None:
            self.spread = spread


from .terrain import TerrainTask  # noqa: E402  (terrain.py needs Task from this file)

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
    "neo3only": partial(ChainTask, jumps=1, neo=1.0, neo_len=(3,), wall_margin=6),   # the pad, one 3-block neo, the diamond
    "neo3back": NeoBackTask,                                # that course, started from a point of a recorded run
    # The 3-block neo alone, mostly from the demo and a quarter from the pad
    "neo3spec": partial(MixTask, ("neo3back", "neo3only"), (0.75, 0.25)),
    # Training mix for the 3-block neo: half the episodes practise it from the demo
    "mixback": partial(MixTask, ("chain", "neos3", "neo3back"), (0.25, 0.25, 0.5)),
    "diag": partial(ChainTask, diag=1.0),                   # every jump corner to corner
    "diagstack": partial(ChainTask, diag=1.0, stack=1.0),   # and a stack beside the take-off wherever one fits
    "dneos": partial(ChainTask, jumps=(1, 2), dneo=1.0),    # diagonal neos only: one or two in a row
    "sprawl": SprawlTask,                                   # several routes; a planner picks one
    # For training: random routes, planned again after an off-route landing, which costs 1
    "sprawlr": partial(SprawlTask, router="random", off_route=1.0),
    "scatter": ScatterTask,                                 # platforms scattered over the whole world, many routes
    "scatterr": partial(ScatterTask, router="random", off_route=1.0),
    "chaind": partial(ChainTask, diag=0.3),                 # a chain where about a third of the jumps are diagonal
    "mixsprawl": partial(MixTask, ("chaind", "neos", "sprawlr"), (0.3, 0.2, 0.5)),
    # The same with stacks: half the jumps diagonal, a stack on every one that can take it, and some diagonal neos
    "chains": partial(ChainTask, diag=0.5, stack=1.0, dneo=0.15),
    "mixstack": partial(MixTask, ("chains", "neos", "sprawlr"), (0.3, 0.2, 0.5)),
    # The same with scatter courses in place of the sprawl ones
    "mixscatter": partial(MixTask, ("chains", "neos", "scatterr"), (0.3, 0.2, 0.5)),
    # Practice aimed at what the policy still misses: scatter courses with more neos (most have
    # platforms near the wall there) and starts from any platform, and chains with more stack jumps
    "scatterf": partial(ScatterTask, router="random", off_route=1.0, neo=0.25, start_anywhere=0.5),
    "chainx": partial(ChainTask, diag=0.8, stack=1.0, dneo=0.15),
    "mixfocus": partial(MixTask, ("chainx", "neos", "scatterf"), (0.3, 0.15, 0.55)),
    # Everything at once, the 3-block neo included (the courses dagger.py merges policies on)
    "mixall": partial(MixTask, ("chainx", "neos", "scatterf", "sprawlr", "neo3spec"), (0.19, 0.09, 0.34, 0.13, 0.25)),
    # The same kinds of course as whole courses, for filming and testing: every one starts on its start pad.
    # mixall is for training: its 3-block neos start part-way through the recorded run (with no curriculum
    # attached, at its last point, just behind the wall) and half its scatter courses start on a random platform.
    # natural ground, crossed along waypoints planned over its blocks (terrain.py)
    "terrain": TerrainTask,
    "hills": partial(TerrainTask, styles=("hills",)),
    "mountain": partial(TerrainTask, styles=("mountain",)),
    "cliffs": partial(TerrainTask, styles=("cliffs",)),
    "forest": partial(TerrainTask, styles=("forest",)),
    "terramix": partial(MixTask, ("terrain", "mixall"), (0.5, 0.5)),     # half natural ground, half the courses
    "showall": partial(MixTask, ("chainx", "neos", "scatter", "sprawl", "neo3only")),
    # neos of every shape, first or mid-course: run-ups of 2 to 4 blocks (neoshapes1: 1 to 4), landings of 1 to 4,
    # the waypoint on any block of the landing. neomix: half those, half what the merged policies were trained on.
    "neoshapes": partial(ChainTask, jumps=(1, 4), neo=0.6, neo_len=(1, 2, 3), neo_run=(2, 3, 4), neo_land=(1, 2, 3, 4),
                         neo_spot="any", wall_margin=6),
    "neoshapes1": partial(ChainTask, jumps=(1, 4), neo=0.6, neo_len=(1, 2, 3), neo_run=(1, 2, 3, 4), neo_land=(1, 2, 3, 4),
                          neo_spot="any", wall_margin=6),
    "neomix": partial(MixTask, ("neoshapes", "mixall"), (0.5, 0.5)),
    "neomix1": partial(MixTask, ("neoshapes1", "mixall"), (0.5, 0.5)),
    "neo": NeoTask, "neo2": partial(NeoTask, neo=2), "neo3": partial(NeoTask, neo=3, length=15),
    "neo3short": partial(NeoTask, neo=3, length=10),     # the original 3-block run-up
}


def make_task(task, **kwargs):
    if isinstance(task, Task):
        return task
    return TASKS[task](**kwargs)
