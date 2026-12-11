"""Minecraft-style voxel environment for Gymnasium.

A small block world with Minecraft Java Edition's player movement, a
first-person look direction, block breaking and block placing. The task (world
layout, reward, end condition) is plugged in from tasks.py, so the same core
runs every task.

Coordinates follow Minecraft: +Y is up, yaw 0 faces +Z, yaw increases clockwise
when seen from above, and positive pitch looks down.

ACTION: nine discrete choices per decision (gymnasium MultiDiscrete)
    0 forward/back   0 none, 1 W, 2 S
    1 strafe         0 none, 1 A (left), 2 D (right)
    2 jump           0 off, 1 held
    3 sprint         0 off, 1 held
    4 sneak          0 off, 1 held
    5 attack         0 off, 1 held (left click: hold to break a block)
    6 use            0 off, 1 pressed (right click: place a block)
    7 turn           index into turn_bins, degrees per tick, + is right
    8 look           index into turn_bins, degrees per tick, + is down
Each decision is held for action_repeat game ticks (20 ticks = 1 second).

OBSERVATION: one flat float vector, see MinecraftEnv._get_obs.

MOVEMENT follows the per-tick formulas documented on minecraft.wiki (Player,
Sprinting) and mcpk.wiki (Horizontal/Vertical Movement Formulas, 45 Strafe):
ground and air acceleration, the 0.98 input factor and the diagonal-input
quirk behind 45-degree strafes, sprinting and the sprint-jump boost, the
10-tick jump cooldown, the 0.003 momentum cutoff, and velocity being cancelled
by ceilings and walls (which gives head-hitter jumps). The tests check walking
4.317 m/s, sprinting 5.612 m/s, sprint-jumping 7.127 m/s, a 1.2522-block jump
and 12 ticks of air time against the wiki's figures.

SNEAKING follows the game's own code (checked against the 26.3 client):
  - Holding sneak stops the player walking off an edge from that same tick.
    Only the distance moved is cut; the speed is kept.
  - The slow-down (input x0.3), the 1.5-block hitbox and the lower eyes start
    one tick after the key goes down and end one tick after it comes up.
  - Sprint cannot be started while sneaking, but a sprint already under way
    carries on.
  - The player stays crouched after the key is released for as long as there
    is no room to stand.

SPRINT AND WALLS follow the game's own code too (26.3 client,
LocalPlayer.isHorizontalCollisionMinor and shouldStopRunSprinting): running
into a block stops a sprint on the next tick, unless the hit was a glancing
one. A hit is glancing ("minor") when the way the player actually moved that
tick, after being stopped on one axis, is within 8 degrees of the way the
movement keys point. Sliding along a wall while holding into it only
slightly keeps the sprint; so does clipping a corner. minor_collision=False
gives the older rule here, where any contact stopped it.

Left out or simplified: hunger, fall damage, status effects, slabs
and stairs (so no step-up), non-default block slipperiness and the game's
sine lookup table. Lava ends the episode instead of doing damage.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Block ids
AIR, STONE, DIAMOND, LAVA = 0, 1, 2, 3
SOLID = (STONE, DIAMOND)       # blocks the player collides with and can target
BREAKABLE = (DIAMOND,)         # blocks that left click can break

# Player size and reach, in blocks
PLAYER_HALF_WIDTH = 0.3
PLAYER_HEIGHT = 1.8
EYE_HEIGHT = 1.62
SNEAK_HEIGHT = 1.5
SNEAK_EYE_HEIGHT = 1.27
REACH = 4.5

# Movement constants, in blocks and ticks
GRAVITY = 0.08
DRAG_Y = 0.98
JUMP_VELOCITY = 0.42
JUMP_COOLDOWN = 10             # ticks before a held jump key can jump again
GROUND_ACCEL = 0.1
AIR_ACCEL = 0.02
SPRINT_MULTIPLIER = 1.3
SPRINT_JUMP_BOOST = 0.2        # added along the facing direction on a sprint jump
GROUND_FRICTION = 0.546        # block slipperiness 0.6 * 0.91
AIR_FRICTION = 0.91
INPUT_SCALE = 0.98
SNEAK_INPUT = 0.3              # movement keys count this much while sneaking
EDGE_STEP = 0.05               # a sneaking move is cut back in steps of this size
SAFE_FALL = 3.0                # blocks fallen without harm; each whole block beyond costs one health point (half a heart)
MAX_HEALTH = 20
STEP_HEIGHT = 0.6              # ground this close below the feet counts as "an edge to stay on"
MOMENTUM_CUTOFF = 0.003        # smaller speeds are set to zero
MINOR_COLLISION = 0.13962634   # radians (8 degrees): a wall hit at less than this off the keys' direction keeps a sprint
RESTING_VY = -GRAVITY * DRAG_Y  # vertical speed of a player standing still
EPS = 1e-6

FORWARD_KEYS = (0.0, 1.0, -1.0)     # none, W, S
STRAFE_KEYS = (0.0, 1.0, -1.0)      # none, A (left), D (right)
DEFAULT_TURN_BINS = (-10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0)
# The same with two slower speeds, for lining up exactly. A turn is held for
# every tick of a decision, so at 2 ticks per decision the smallest change of
# facing is 2 degrees with the default speeds and 0.2 degrees with these.
# (One count of the mouse at the game's default sensitivity is about 0.15.)
FINE_TURN_BINS = (-10.0, -3.0, -1.0, -0.3, -0.1, 0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
HEAD_SIZE = 25                      # observation values before the block grid


class MinecraftEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(
        self,
        task="reach",
        size=(32, 8, 32),
        action_repeat=4,
        max_steps=300,
        turn_bins=DEFAULT_TURN_BINS,
        view_radius=5,
        view_down=2,
        view_up=3,
        grid="full",
        grid_frame="world",
        break_ticks=25,
        shaping="discounted",
        gamma=0.99,
        step_penalty=None,
        lava="shown",
        minor_collision=True,
        fall_damage=True,
        render_mode=None,
        task_kwargs=None,
    ):
        """
        task          name from tasks.TASKS, or a Task object
        size          world size in blocks (X, Y, Z)
        action_repeat game ticks each decision is held for
        max_steps     decisions per episode before truncation
        turn_bins     the turn speeds on offer, in degrees per tick; used for
                      both turning and looking up/down
        view_radius   how many blocks the block grid reaches horizontally
        view_down     layers of the grid below the feet (1 = the block stood on,
                      2 also shows a landing one block lower)
        view_up       layers above the feet layer (3 covers the body, the
                      block above the head and one more)
        grid          "full": all around the player
                      "front": only from one block behind to view_radius ahead
                      (needs grid_frame="agent")
        grid_frame    "world": grid rows and columns follow the world's x and z
                      "agent": grid is turned to the player's facing, so
                      "ahead" is always the same cells
        break_ticks   ticks of held left click needed to break a block
                      (25 = a diamond block with an iron pickaxe)
        shaping       how progress toward the goal is rewarded each decision,
                      where phi is the task's "how close to done" score:
                      "discounted": gamma * phi(s') - phi(s), the
                          potential-based form. Because phi is a large positive
                          number, standing still costs (1 - gamma) * phi.
                      "difference": phi(s') - phi(s). Standing still costs
                          nothing beyond the step penalty.
                      "none": no shaping; only the step penalty and the
                          success or death reward.
        gamma         discount used by shaping="discounted"; set it to the
                      same value as the learning algorithm's gamma
        step_penalty  cost of each decision, instead of the task's own (0.01).
                      Halve it along with action_repeat to keep the cost of
                      a second the same.
        minor_collision  True: a glancing wall hit does not stop a sprint, as in
                      the game (see SPRINT AND WALLS above). False: any wall
                      hit does, which is what policies trained before this
                      option existed learned on.
        fall_damage   True: a fall of more than 3 blocks takes health, one point
                      (half a heart) for each whole block beyond 3, as in the
                      game, and the player dies when its 20 points are gone.
                      Each point lost also costs the task's damage_penalty.
                      The health is not part of the observation.
        lava          how the block grid shows lava.
                      "shown": as -1, in the same cells that hold 1 for solid.
                      "hidden": as air. Lava only ever lies on the world's
                          floor, and the grid reaches two layers below the
                          feet, so it is seen from the lowest two heights and
                          from nowhere else: a course there looks different
                          from the same course higher up, for no difference
                          in how it is played.
                      "channel": in a second grid of its own (1 lava, 0 not),
                          after the first, which then holds only solid or
                          not. To a weight that reads a cell for ground,
                          lava no longer counts as the opposite of ground.
                          The first part of the observation is exactly the
                          "hidden" one, so a policy can be given the second
                          grid with weights of zero and start out playing as
                          it does with lava hidden (see widen.py).
        """
        from .tasks import make_task

        if grid not in ("full", "front") or grid_frame not in ("world", "agent"):
            raise ValueError("grid must be 'full' or 'front'; grid_frame 'world' or 'agent'")
        if grid == "front" and grid_frame != "agent":
            raise ValueError("grid='front' needs grid_frame='agent'")
        if shaping not in ("discounted", "difference", "none"):
            raise ValueError("shaping must be 'discounted', 'difference' or 'none'")
        if lava not in ("shown", "hidden", "channel"):
            raise ValueError("lava must be 'shown', 'hidden' or 'channel'")

        self.size = self._own_size = tuple(size)
        self.action_repeat = action_repeat
        self.max_steps = max_steps
        self.turn_bins = tuple(float(b) for b in turn_bins)
        self.view_radius = view_radius
        self.view_down = view_down
        self.view_up = view_up
        self.grid = grid
        self.grid_frame = grid_frame
        self.break_ticks = break_ticks
        self.shaping = shaping
        self.gamma = gamma
        self.lava = lava
        self.minor_collision = minor_collision
        self.fall_damage = fall_damage
        self.render_mode = render_mode
        self.task = make_task(task, **(task_kwargs or {}))
        self.step_penalty = self.task.step_penalty if step_penalty is None else step_penalty

        n_turn = len(self.turn_bins)
        self.action_space = spaces.MultiDiscrete([3, 3, 2, 2, 2, 2, 2, n_turn, n_turn])

        # Block grid offsets: forward/left in the agent frame, x/z in the world frame
        r = view_radius
        ahead = np.arange(-1 if grid == "front" else -r, r + 1)
        side = np.arange(-r, r + 1)
        self._grid_a, self._grid_b = np.meshgrid(ahead, side, indexing="ij")
        self._grid_y = np.arange(-view_down, view_up + 1)
        self._grid_shape = (len(ahead), len(self._grid_y), len(side))
        n_obs = HEAD_SIZE + int(np.prod(self._grid_shape)) * (2 if lava == "channel" else 1)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(n_obs,), dtype=np.float32)

        # Padding of the observation copy of the world, so lookups never leave
        # the array. A turned grid reaches further along the diagonals.
        self._pad = math.ceil(r * 1.5) + 2
        self._pad_y = (view_down + 2, view_up + 2)

        X, Y, Z = self.size
        self.blocks = np.zeros((X, Y, Z), dtype=np.int8)
        self._reset_state()

    # ------------------------------------------------------------------ world

    def _reset_state(self):
        self.pos = [0.0, 0.0, 0.0]      # feet centre
        self.vel = [0.0, RESTING_VY, 0.0]
        self.yaw = 0.0                  # degrees
        self.pitch = 0.0                # degrees, positive looks down
        self.on_ground = False
        self.sprinting = False
        self.sneaking = False           # crouched; follows the sneak key one tick late
        self.height = PLAYER_HEIGHT     # 1.8 standing, 1.5 crouched
        self.fall_distance = 0.0        # blocks fallen since last on the ground
        self.hit_wall = False           # ran into a block sideways last tick, squarely enough to stop a sprint
        self.jump_delay = 0
        self.dead = False
        self.health = MAX_HEALTH        # health points, two to a heart; only falls take any away
        self.hurt = 0                   # health points lost during the current decision
        self.goal = (0, 0, 0)           # block the task is about
        self.waypoints = []             # points to pass in order, if the task sets any
        self.waypoint_index = 0         # the one being headed for
        self.inventory = 0              # blocks available to place
        self.mine_target = None
        self.mine_progress = 0
        self.steps = 0
        self._state_placed = False      # a task put a whole player state in place (set_player_state)

    def resize(self, size):
        """Give the world another size, empty, for this episode. For a task's
        build(), when its world does not fit the size the environment was made
        with (TerrainTask); reset() puts that size back before the next build."""
        self.size = tuple(size)
        self.blocks = np.zeros(self.size, dtype=np.int8)

    def in_bounds(self, x, y, z):
        X, Y, Z = self.size
        return 0 <= x < X and 0 <= y < Y and 0 <= z < Z

    def get_block(self, x, y, z):
        """Block id at integer coordinates. Outside the world is AIR."""
        if not self.in_bounds(x, y, z):
            return AIR
        return int(self.blocks[x, y, z])

    def set_block(self, x, y, z, block):
        self.blocks[x, y, z] = block
        p = self._pad
        self._obs_world[x + p, y + self._pad_y[0], z + p] = _obs_code(block) if self.lava != "hidden" else max(_obs_code(block), 0.0)

    def fill(self, x0, x1, y0, y1, z0, z1, block):
        """Fill the box [x0, x1) x [y0, y1) x [z0, z1) with one block type."""
        self.blocks[x0:x1, y0:y1, z0:z1] = block

    def _is_solid(self, x, y, z):
        """Solid for collisions. The world has invisible walls on its sides,
        and nothing above or below it."""
        X, Y, Z = self.size
        if x < 0 or x >= X or z < 0 or z >= Z:
            return True
        if y < 0 or y >= Y:
            return False
        return self.blocks[x, y, z] in SOLID

    def _rebuild_obs_world(self):
        """Copy of the world used for the observation grid: 1 solid, -1 lava
        (0 with lava="hidden"), 0 air, padded so that the side walls read as solid."""
        X, Y, Z = self.size
        p = self._pad
        lo, hi = self._pad_y
        w = np.ones((X + 2 * p, Y + lo + hi, Z + 2 * p), dtype=np.float32)
        inner = np.zeros((X, Y + lo + hi, Z), dtype=np.float32)
        inner[:, lo:lo + Y, :][np.isin(self.blocks, SOLID)] = 1.0
        if self.lava != "hidden":
            inner[:, lo:lo + Y, :][self.blocks == LAVA] = -1.0
        w[p:p + X, :, p:p + Z] = inner
        self._obs_world = w

    # ---------------------------------------------------------------- physics

    def _cells(self, x, y, z, height=None):
        """Integer block ranges overlapped by the player's box at (x, y, z).
        The box is as tall as the player currently is unless height is given."""
        hw = PLAYER_HALF_WIDTH
        h = self.height if height is None else height
        return (
            range(math.floor(x - hw + EPS), math.floor(x + hw - EPS) + 1),
            range(math.floor(y + EPS), math.floor(y + h - EPS) + 1),
            range(math.floor(z - hw + EPS), math.floor(z + hw - EPS) + 1),
        )

    def _collides(self, x, y, z, height=None):
        xs, ys, zs = self._cells(x, y, z, height)
        for bx in xs:
            for by in ys:
                for bz in zs:
                    if self._is_solid(bx, by, bz):
                        return True
        return False

    def _touches(self, block):
        xs, ys, zs = self._cells(*self.pos)
        for bx in xs:
            for by in ys:
                for bz in zs:
                    if self.get_block(bx, by, bz) == block:
                        return True
        return False

    def _move(self, axis, d):
        """Move along one axis and stop at the first solid block; returns True
        if it hit one. The block hit is taken to be the one containing the
        leading face, which holds for a move of under a block. A longer one (a
        fall of more than about 8 blocks gets that fast) is made in parts."""
        if d == 0.0:
            return False
        if abs(d) > 0.9:
            parts = math.ceil(abs(d) / 0.9)
            return any(self._move(axis, d / parts) for _ in range(parts))
        p = self.pos
        p[axis] += d
        if not self._collides(*p):
            return False
        hw = PLAYER_HALF_WIDTH
        if axis == 1:
            if d < 0:
                p[1] = math.floor(p[1]) + 1.0
                self.on_ground = True
            else:
                p[1] = math.floor(p[1] + self.height) - self.height - EPS
        elif d > 0:
            p[axis] = math.floor(p[axis] + hw) - hw - EPS
        else:
            p[axis] = math.floor(p[axis] - hw) + 1.0 + hw + EPS
        self.vel[axis] = 0.0
        return True

    def _ground_within(self, dx, dz, depth):
        """True if a solid block lies within `depth` below the feet, with the
        player's box shifted sideways by (dx, dz)."""
        x, y, z = self.pos[0] + dx, self.pos[1], self.pos[2] + dz
        hw = PLAYER_HALF_WIDTH - 1e-7
        for bx in range(math.floor(x - hw), math.floor(x + hw) + 1):
            for by in range(math.floor(y - depth - 1e-7), math.ceil(y)):
                for bz in range(math.floor(z - hw), math.floor(z + hw) + 1):
                    if self._is_solid(bx, by, bz):
                        return True
        return False

    def _back_off_from_edge(self, dx, dz):
        """Shorten a sideways move so the player's box stays over ground.
        Each axis is cut back 0.05 at a time until there is ground under the
        new spot (or the move is gone), then both together for the diagonal.
        This is the game's Player.maybeBackOffFromEdge."""
        def shorten(d):
            return 0.0 if abs(d) <= EDGE_STEP else d - math.copysign(EDGE_STEP, d)

        while dx != 0.0 and not self._ground_within(dx, 0.0, STEP_HEIGHT):
            dx = shorten(dx)
        while dz != 0.0 and not self._ground_within(0.0, dz, STEP_HEIGHT):
            dz = shorten(dz)
        while dx != 0.0 and dz != 0.0 and not self._ground_within(dx, dz, STEP_HEIGHT):
            dx, dz = shorten(dx), shorten(dz)
        return dx, dz

    def _tick(self, turn, look, forward, strafe, jump, sprint, sneak, attack, use):
        """Advance the game by one tick (1/20 s).
        turn, look: degrees to rotate this tick. forward, strafe: -1, 0 or 1.
        The rest are key states."""
        v = self.vel

        # Look
        self.yaw = (self.yaw + turn + 180.0) % 360.0 - 180.0
        self.pitch = min(90.0, max(-90.0, self.pitch + look))
        s, c = math.sin(math.radians(self.yaw)), math.cos(math.radians(self.yaw))

        # Very small speeds are dropped to zero
        for i in range(3):
            if abs(v[i]) < MOMENTUM_CUTOFF:
                v[i] = 0.0

        # Sprint starts with the sprint key while moving forward, and lasts
        # until forward is released or a wall is hit. It cannot start while
        # crouched, but crouching does not end it.
        if forward <= 0 or self.hit_wall:
            self.sprinting = False
        elif sprint and not self.sneaking:
            self.sprinting = True

        # Jump: needs the ground and no cooldown. Releasing the key clears
        # the cooldown. A sprint jump adds a push along the facing direction.
        was_on_ground = self.on_ground
        if self.jump_delay > 0:
            self.jump_delay -= 1
        if not jump:
            self.jump_delay = 0
        elif was_on_ground and self.jump_delay == 0:
            v[1] = JUMP_VELOCITY
            if self.sprinting:
                v[0] -= s * SPRINT_JUMP_BOOST
                v[2] += c * SPRINT_JUMP_BOOST
            self.jump_delay = JUMP_COOLDOWN

        # Movement keys, as in the 26.3 client (LocalPlayer.modifyInput). Its applyInput
        # skips LivingEntity.applyInput's second 0.98 for the player being controlled.
        # Movement keys. Each input is scaled by 0.98; the pair is only
        # shortened to length 1 when it is longer than that, so a diagonal
        # (W plus A or D) ends up 2% stronger than W alone.
        scale = INPUT_SCALE * (SNEAK_INPUT if self.sneaking else 1.0)
        forward *= scale
        strafe *= scale
        length = math.hypot(forward, strafe)
        if length > 1.0:
            forward, strafe = forward / length, strafe / length
        accel = GROUND_ACCEL if was_on_ground else AIR_ACCEL
        if self.sprinting:
            accel *= SPRINT_MULTIPLIER
        v[0] += (strafe * c - forward * s) * accel
        v[2] += (forward * c + strafe * s) * accel

        # Sneak key: do not walk off an edge. This uses the key itself, so it
        # works from the tick it is pressed. It applies on the ground, and in
        # the last 0.6 of a short drop onto ground; never while moving up.
        # Only the distance moved is cut, the velocity is left alone.
        dx, dz = v[0], v[2]
        if sneak and v[1] <= 0.0 and (was_on_ground or (
                self.fall_distance < STEP_HEIGHT
                and self._ground_within(0.0, 0.0, STEP_HEIGHT - self.fall_distance))):
            dx, dz = self._back_off_from_edge(dx, dz)

        # Move: up/down first, then the larger of the two sideways moves
        x_before, y_before, z_before = self.pos
        self.on_ground = False
        self._move(1, v[1])
        if abs(dx) < abs(dz):
            hit_z = self._move(2, dz)
            hit_x = self._move(0, dx)
        else:
            hit_x = self._move(0, dx)
            hit_z = self._move(2, dz)
        self.hit_wall = hit_x or hit_z
        if self.hit_wall and self.minor_collision:
            # The game's test: the angle between where the keys point and where the player went
            key_x, key_z = strafe * c - forward * s, forward * c + strafe * s
            went_x, went_z = self.pos[0] - x_before, self.pos[2] - z_before
            keys, went = key_x * key_x + key_z * key_z, went_x * went_x + went_z * went_z
            if keys >= 1e-5 and went >= 1e-5:
                cosine = (key_x * went_x + key_z * went_z) / math.sqrt(keys * went)
                self.hit_wall = math.acos(max(-1.0, min(1.0, cosine))) >= MINOR_COLLISION
        # As in the 26.3 client (Entity.checkFallDamage, LivingEntity.calculateFallDamage): the way down is
        # added up every tick, the one it lands on included, and counted from the top of a jump
        if self.pos[1] < y_before:
            self.fall_distance += y_before - self.pos[1]
        if self.on_ground:
            if self.fall_damage:
                harm = max(0, math.floor(self.fall_distance + 1e-6 - SAFE_FALL))
                self.health -= harm
                self.hurt += harm
            self.fall_distance = 0.0

        # Gravity and friction, using the ground state from before the move
        v[1] = (v[1] - GRAVITY) * DRAG_Y
        friction = GROUND_FRICTION if was_on_ground else AIR_FRICTION
        v[0] *= friction
        v[2] *= friction

        # Crouch or stand up for the next tick. Standing up needs headroom.
        self.sneaking = sneak or (self.sneaking and self._collides(*self.pos, height=PLAYER_HEIGHT))
        self.height = SNEAK_HEIGHT if self.sneaking else PLAYER_HEIGHT

        if self._touches(LAVA) or self.pos[1] < -2.0 or self.health <= 0:
            self.dead = True
            return

        # Clicks
        hit = self.raycast() if (attack or use) else None
        if attack and hit is not None and self.get_block(*hit[0]) in BREAKABLE:
            if hit[0] == self.mine_target:
                self.mine_progress += 1
            else:
                self.mine_target, self.mine_progress = hit[0], 1
            if self.mine_progress >= self.break_ticks:
                self.set_block(*hit[0], AIR)
                self.mine_target, self.mine_progress = None, 0
        else:
            self.mine_target, self.mine_progress = None, 0

        if use and hit is not None and self.inventory > 0:
            (bx, by, bz), (nx, ny, nz), _ = hit
            px, py, pz = bx + nx, by + ny, bz + nz
            if self.in_bounds(px, py, pz) and self.get_block(px, py, pz) == AIR:
                self.set_block(px, py, pz, STONE)
                if self._collides(*self.pos):      # would be inside the player
                    self.set_block(px, py, pz, AIR)
                else:
                    self.inventory -= 1

    # ------------------------------------------------------------------- look

    def eye(self):
        eye_height = SNEAK_EYE_HEIGHT if self.sneaking else EYE_HEIGHT
        return (self.pos[0], self.pos[1] + eye_height, self.pos[2])

    def look_vector(self):
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        cp = math.cos(pitch)
        return (-math.sin(yaw) * cp, -math.sin(pitch), math.cos(yaw) * cp)

    def raycast(self, max_dist=REACH):
        """First solid block along the line of sight.
        Returns (block, face normal, distance) or None. Steps through the grid
        one cell boundary at a time."""
        o = self.eye()
        d = self.look_vector()
        cell = [math.floor(o[0]), math.floor(o[1]), math.floor(o[2])]
        step, t_max, t_delta = [0, 0, 0], [math.inf] * 3, [math.inf] * 3
        for i in range(3):
            if d[i] > 0:
                step[i] = 1
                t_max[i] = (cell[i] + 1 - o[i]) / d[i]
                t_delta[i] = 1.0 / d[i]
            elif d[i] < 0:
                step[i] = -1
                t_max[i] = (cell[i] - o[i]) / d[i]
                t_delta[i] = -1.0 / d[i]
        t = 0.0
        normal = (0, 0, 0)
        while t <= max_dist:
            if self.get_block(*cell) in SOLID:
                return tuple(cell), normal, t
            i = t_max.index(min(t_max))
            t = t_max[i]
            t_max[i] += t_delta[i]
            cell[i] += step[i]
            normal = tuple(-step[i] if j == i else 0 for j in range(3))
        return None

    # ----------------------------------------------------------- goal helpers

    def goal_center(self):
        return (self.goal[0] + 0.5, self.goal[1] + 0.5, self.goal[2] + 0.5)

    def target(self, ahead=0):
        """The point the player should head for now: the current waypoint, or
        the one `ahead` places after it (past the end, the last one repeats).
        A task with no waypoints has one target, the middle of the goal block."""
        if not self.waypoints:
            return self.goal_center()
        return self.waypoints[min(self.waypoint_index + ahead, len(self.waypoints) - 1)]

    def horizontal_distance_to_goal(self):
        g = self.goal_center()
        return math.hypot(g[0] - self.pos[0], g[2] - self.pos[2])

    def eye_distance_to_goal(self):
        return math.dist(self.eye(), self.goal_center())

    def aim_alignment(self):
        """Cosine of the angle between the look direction and the goal."""
        e, g, look = self.eye(), self.goal_center(), self.look_vector()
        rel = (g[0] - e[0], g[1] - e[1], g[2] - e[2])
        dist = math.sqrt(sum(v * v for v in rel)) or 1.0
        return sum(a * b for a, b in zip(look, rel)) / dist

    # ------------------------------------------------------------ observation

    def _get_obs(self):
        """Layout of the observation vector:
         0-2   velocity: forward, up, left (relative to facing)
         3     on ground
         4     sprinting
         5     sneaking (crouched)
         6-7   sin, cos of yaw
         8-9   sin, cos of pitch
         10-12 target (current waypoint, or the goal) relative to the eyes:
               forward, up, left
         13    distance to the target
         14-16 the target after that one, relative to the eyes: forward, up,
               left (the same point again if there is none)
         17    aim alignment with the goal block (1 = looking straight at it)
         18    crosshair is on the goal block
         19    crosshair is on any solid block within reach
         20    distance to the block under the crosshair (1 if none)
         21    mining progress, 0 to 1
         22    blocks left to place
         23-24 position inside the current block, x and z
         25+   block grid around the feet: 1 solid, -1 lava, 0 air.
               With lava="channel", two grids one after the other: 1 solid
               and 0 not, then 1 lava and 0 not.
               Flattened in (a, y, b) order, y from view_down below the feet
               to view_up above. With grid_frame="world", a and b are the
               world's x and z. With grid_frame="agent", a counts blocks
               ahead and b counts blocks to the left.
        """
        yaw = math.radians(self.yaw)
        s, c = math.sin(yaw), math.cos(yaw)
        fx, fz = -s, c          # forward
        lx, lz = c, s           # left
        vx, vy, vz = self.vel
        e, g, n = self.eye(), self.target(), self.target(1)
        rx, ry, rz = g[0] - e[0], g[1] - e[1], g[2] - e[2]
        nx, ny, nz = n[0] - e[0], n[1] - e[1], n[2] - e[2]
        hit = self.raycast()
        pitch = math.radians(self.pitch)

        head = [
            (vx * fx + vz * fz) / 0.25,
            vy / 0.25,
            (vx * lx + vz * lz) / 0.25,
            1.0 if self.on_ground else 0.0,
            1.0 if self.sprinting else 0.0,
            1.0 if self.sneaking else 0.0,
            s, c,
            math.sin(pitch), math.cos(pitch),
            (rx * fx + rz * fz) / 8.0,
            ry / 8.0,
            (rx * lx + rz * lz) / 8.0,
            math.dist(e, g) / 16.0,
            (nx * fx + nz * fz) / 8.0,
            ny / 8.0,
            (nx * lx + nz * lz) / 8.0,
            self.aim_alignment(),
            1.0 if hit is not None and hit[0] == self.goal else 0.0,
            1.0 if hit is not None else 0.0,
            hit[2] / REACH if hit is not None else 1.0,
            self.mine_progress / self.break_ticks,
            min(self.inventory, 8) / 8.0,
            self.pos[0] % 1.0,
            self.pos[2] % 1.0,
        ]

        # Block grid: look up the block under each grid point
        X, Y, Z = self.size
        p = self._pad
        px, pz = self.pos[0], self.pos[2]
        if self.grid_frame == "agent":
            wx = px + self._grid_a * fx + self._grid_b * lx
            wz = pz + self._grid_a * fz + self._grid_b * lz
        else:
            wx = math.floor(px) + 0.5 + self._grid_a
            wz = math.floor(pz) + 0.5 + self._grid_b
        ix = np.clip(np.floor(wx).astype(np.intp), -p, X - 1 + p) + p
        iz = np.clip(np.floor(wz).astype(np.intp), -p, Z - 1 + p) + p
        feet = min(max(math.floor(self.pos[1] + EPS), -1), Y)
        iy = feet + self._grid_y + self._pad_y[0]
        grid = self._obs_world[ix[:, None, :], iy[None, :, None], iz[:, None, :]]

        grids = [grid.ravel()] if self.lava != "channel" else [np.maximum(grid, 0.0).ravel(), (grid < 0.0).ravel()]
        obs = np.concatenate([np.asarray(head, dtype=np.float32), *grids], dtype=np.float32)
        return np.clip(obs, -5.0, 5.0)

    # ---------------------------------------------------------- Gymnasium API

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.size != self._own_size:
            self.resize(self._own_size)
        self.blocks[:] = AIR
        self._reset_state()
        self.task.build(self, self.np_random)   # sets blocks, pos, yaw, goal
        self._rebuild_obs_world()
        if not self._state_placed:
            # The task only chose a spot: work out whether that is standing. A
            # placed state keeps its own flag, which can be True with no ground
            # underneath: on the tick a player lands and slides past an edge it
            # still counts as on the ground, and can jump.
            self.on_ground = self._collides(self.pos[0], self.pos[1] - 0.01, self.pos[2])
        self._phi = self.task.potential(self)
        return self._get_obs(), self._info(False)

    def respawn(self):
        """Put the player back on the last waypoint it reached, alive and
        standing still, facing a random way as at the start of an episode. The
        world, the waypoints and how far along them it got stay as they are,
        and the time limit starts again. For looking at a policy (can it make
        this jump at all?); training never calls it. Returns the observation."""
        point = self.task.respawn_point(self)
        if point is None:
            raise ValueError("this task has no waypoints to respawn on")
        self.pos = list(point)
        self.vel = [0.0, RESTING_VY, 0.0]
        self.yaw, self.pitch = float(self.np_random.uniform(-180, 180)), 0.0
        self.on_ground, self.sprinting, self.sneaking = True, False, False
        self.height, self.fall_distance = PLAYER_HEIGHT, 0.0
        self.hit_wall, self.jump_delay = False, 0
        self.dead = False
        self.health, self.hurt = MAX_HEALTH, 0
        self.steps = 0
        self._phi = self.task.potential(self)
        return self._get_obs()

    # Everything about the player that the next tick depends on. The world,
    # the waypoints and the step count are not part of it.
    PLAYER_STATE = ("pos", "vel", "yaw", "pitch", "on_ground", "sprinting", "sneaking",
                    "height", "fall_distance", "hit_wall", "jump_delay")

    def player_state(self):
        """A copy of the player's state, to hand back to set_player_state()."""
        return {k: list(v) if isinstance(v, list) else v for k, v in ((k, getattr(self, k)) for k in self.PLAYER_STATE)}

    def set_player_state(self, state):
        """Put the player into a state from player_state(): same place, speed,
        facing, and the same things it could do next (mid-jump stays mid-jump)."""
        for k in self.PLAYER_STATE:
            v = state[k]
            setattr(self, k, list(v) if isinstance(v, (list, tuple)) else v)
        self.dead = False
        self._state_placed = True

    def call_task(self, method, *args):
        """Call a method of the task. Training code uses this to reach the task
        through a vectorised env (venv.env_method("call_task", ...))."""
        return getattr(self.task, method)(*args)

    def step(self, action):
        a = np.asarray(action).astype(int).ravel()
        forward, strafe = FORWARD_KEYS[a[0]], STRAFE_KEYS[a[1]]
        jump, sprint, sneak = bool(a[2]), bool(a[3]), bool(a[4])
        attack, use = bool(a[5]), bool(a[6])
        turn, look = self.turn_bins[a[7]], self.turn_bins[a[8]]
        self.hurt = 0
        for t in range(self.action_repeat):
            # A held right click places one block per decision, not one per tick
            self._tick(turn, look, forward, strafe, jump, sprint, sneak, attack, use and t == 0)
            self.task.update(self)
            if self.dead or self.task.finished(self):
                break
        self.steps += 1

        terminated, success, bonus = self.task.outcome(self)
        reward = bonus - self.step_penalty
        if not self.dead:
            reward -= self.hurt * self.task.damage_penalty
        if not terminated and self.shaping != "none":
            phi = self.task.potential(self)
            discount = self.gamma if self.shaping == "discounted" else 1.0
            reward += discount * phi - self._phi
            self._phi = phi
        truncated = (not terminated) and self.steps >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, self._info(success)

    def _info(self, success):
        return {
            "is_success": bool(success),
            "distance": self.horizontal_distance_to_goal(),
            "dead": self.dead,
            "health": self.health,
            **self.task.info(self),
        }

    # ----------------------------------------------------------------- render

    def render(self):
        """Top-down picture of the world as an RGB array (rows are z, columns
        are x). The player is the red dot, the line is the facing direction."""
        X, Y, Z = self.size
        scale = 24
        img = np.zeros((Z, X, 3), dtype=np.uint8)
        img[:] = (20, 20, 30)
        for x in range(X):
            for z in range(Z):
                column = self.blocks[x, :, z]
                tops = np.nonzero(column)[0]
                if len(tops) == 0:
                    continue
                y = int(tops[-1])
                block = int(column[y])
                if block == DIAMOND:
                    img[z, x] = (80, 220, 230)
                elif block == LAVA:
                    img[z, x] = (240, 110, 20)
                else:
                    shade = min(255, 100 + 30 * y)
                    img[z, x] = (shade, shade, shade)
        img = img.repeat(scale, axis=0).repeat(scale, axis=1)

        zz, xx = np.ogrid[:Z * scale, :X * scale]
        px, pz = self.pos[0] * scale, self.pos[2] * scale
        img[(xx - px) ** 2 + (zz - pz) ** 2 <= (0.35 * scale) ** 2] = (220, 40, 40)
        yaw = math.radians(self.yaw)
        for k in np.linspace(0.0, 1.0, 2 * scale):
            lx = int(px - math.sin(yaw) * k * scale)
            lz = int(pz + math.cos(yaw) * k * scale)
            if 0 <= lx < X * scale and 0 <= lz < Z * scale:
                img[max(lz - 1, 0):lz + 2, max(lx - 1, 0):lx + 2] = (255, 255, 255)
        return img


def _obs_code(block):
    if block in SOLID:
        return 1.0
    if block == LAVA:
        return -1.0
    return 0.0
