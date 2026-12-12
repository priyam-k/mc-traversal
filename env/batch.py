"""The player's movement for many worlds at once, as tensors.

MinecraftEnv._tick moves one player through one world with Python numbers.
BatchPlayers.tick does the same sums for N players, each in a world of its
own, with every quantity a tensor with one entry per player. On a GPU the
time a tick takes hardly depends on N, so thousands of worlds cost about what
one does.

Every `if` of _tick is a mask here: both sides are worked out for every
player and torch.where keeps the one that applies. The loops whose length
depends on the player (the sneaking back-off from an edge, a fast fall made
in parts) run until no player needs another turn.

BatchPlayers is the movement and the observation: looking, walking,
sprinting, jumping, sneaking, collisions, fall damage, lava, and what the
policy is shown. Breaking and placing blocks are left out. BatchTerrain is
TerrainTask on top of it: the waypoints, the reward, how episodes end and
start. The courses of tasks.py are not here yet. batch_check.py plays the
same keys in both simulators and compares them.

The worlds are a pool, and each player has the number of the world it is in,
so many players can share one world and the blocks are stored once.
"""

import math

import numpy as np
import torch

from .mc_env import (AIR_ACCEL, AIR_FRICTION, DRAG_Y, EDGE_STEP, EPS, EYE_HEIGHT, FINE_TURN_BINS, FORWARD_KEYS, GRAVITY,
                     GROUND_ACCEL, GROUND_FRICTION, INPUT_SCALE, JUMP_COOLDOWN, JUMP_VELOCITY, LAVA, MAX_HEALTH,
                     MINOR_COLLISION, MOMENTUM_CUTOFF, PLAYER_HALF_WIDTH, PLAYER_HEIGHT, REACH, RESTING_VY, SAFE_FALL,
                     SNEAK_EYE_HEIGHT, SNEAK_HEIGHT, SNEAK_INPUT, SOLID, SPRINT_JUMP_BOOST, SPRINT_MULTIPLIER,
                     STEP_HEIGHT, STRAFE_KEYS)
from .pathfind import HOP, STEP
from .tasks import Task

FAR = math.hypot(32, 8, 32)        # TerrainTask._far

HW = PLAYER_HALF_WIDTH


class BatchPlayers:
    """worlds   how many worlds the pool holds
    size     (X, Y, Z) of the largest world. A smaller one sits in the corner
             at 0, 0, 0 with its side walls around it.
    players  how many players
    dtype    float64 gives MinecraftEnv's numbers; float32 is for speed

    The observation is the one of grid="front", grid_frame="agent",
    lava="channel", which is what the policies are trained with."""

    def __init__(self, worlds, size, players, device="cpu", dtype=torch.float64, view_radius=5, view_down=2, view_up=3):
        self.size, self.n, self.device, self.dtype = tuple(size), players, torch.device(device), dtype
        X, Y, Z = self.size
        # One cell of padding on every side, and lookups are clamped into it: beyond the sides is wall, above
        # and below is nothing, as MinecraftEnv._is_solid has it
        self.shape = (X + 2, Y + 2, Z + 2)
        self.solid = torch.zeros((worlds, *self.shape), dtype=torch.bool, device=self.device)
        self.stone = torch.zeros((worlds, *self.shape), dtype=torch.bool, device=self.device)    # solid, without the walls
        self.lava = torch.zeros((worlds, *self.shape), dtype=torch.bool, device=self.device)
        self.height_of = torch.zeros(worlds, dtype=torch.long, device=self.device)                 # each world's own Y
        ahead = torch.arange(-1, view_radius + 1, dtype=dtype, device=self.device)
        side = torch.arange(-view_radius, view_radius + 1, dtype=dtype, device=self.device)
        self._grid_a, self._grid_b = torch.meshgrid(ahead, side, indexing="ij")
        self._grid_y = torch.arange(-view_down, view_up + 1, device=self.device)
        zeros = lambda kind: torch.zeros(players, dtype=kind, device=self.device)
        self.world = zeros(torch.long)
        self.pos = torch.zeros((players, 3), dtype=dtype, device=self.device)       # feet centre
        self.vel = torch.zeros((players, 3), dtype=dtype, device=self.device)
        self.vel[:, 1] = RESTING_VY
        self.yaw, self.pitch, self.fall_distance = zeros(dtype), zeros(dtype), zeros(dtype)
        self.height = torch.full((players,), PLAYER_HEIGHT, dtype=dtype, device=self.device)
        self.on_ground, self.sprinting, self.sneaking = zeros(torch.bool), zeros(torch.bool), zeros(torch.bool)
        self.hit_wall, self.dead = zeros(torch.bool), zeros(torch.bool)
        self.jump_delay, self.hurt = zeros(torch.long), zeros(torch.long)
        self.health = torch.full((players,), MAX_HEALTH, dtype=torch.long, device=self.device)
        self._numbers = {}

    def _k(self, value):
        """A number as a tensor of the players' kind. torch.where between two
        plain numbers would give 32-bit ones."""
        if value not in self._numbers:
            self._numbers[value] = torch.tensor(value, dtype=self.dtype, device=self.device)
        return self._numbers[value]

    FIELDS = ("pos", "vel", "yaw", "pitch", "fall_distance", "height", "on_ground", "sprinting", "sneaking",
              "hit_wall", "dead", "jump_delay", "hurt", "health")

    # ------------------------------------------------------------------ worlds

    def set_world(self, number, blocks):
        """Put a block array (as MinecraftEnv.blocks) into the pool."""
        x, y, z = blocks.shape
        X, Y, Z = self.size
        assert x <= X and y <= Y and z <= Z, "the world does not fit the pool"
        solid = np.ones(self.shape, dtype=bool)                 # walls, at every height
        solid[1:x + 1, :, 1:z + 1] = False
        solid[1:x + 1, 1:y + 1, 1:z + 1] = np.isin(blocks, SOLID)
        lava = np.zeros(self.shape, dtype=bool)
        lava[1:x + 1, 1:y + 1, 1:z + 1] = blocks == LAVA
        stone = np.zeros(self.shape, dtype=bool)
        stone[1:x + 1, 1:y + 1, 1:z + 1] = solid[1:x + 1, 1:y + 1, 1:z + 1]
        self.solid[number] = torch.as_tensor(solid, device=self.device)
        self.stone[number] = torch.as_tensor(stone, device=self.device)
        self.lava[number] = torch.as_tensor(lava, device=self.device)
        self.height_of[number] = y

    def _look(self, blocks, x, y, z):
        """What `blocks` (an array with one entry a cell of every world) holds
        at the cells (x, y, z) of each player's world. x, y and z have the
        players along their first axis and go together along the others."""
        SX, SY, SZ = self.shape
        x = (x.long() + 1).clamp_(0, SX - 1)
        y = (y.long() + 1).clamp_(0, SY - 1)
        z = (z.long() + 1).clamp_(0, SZ - 1)
        world = self.world.view(-1, *[1] * (max(x.dim(), y.dim(), z.dim()) - 1))
        return blocks.flatten()[((world * SX + x) * SY + y) * SZ + z]

    def _any(self, blocks, xs, ys, zs):
        """For each player: is any of the cells (x, y, z), x from its row of xs
        and so on, set in `blocks` (solid or lava) of its world?"""
        return self._look(blocks, xs[:, :, None, None], ys[:, None, :, None], zs[:, None, None, :]).flatten(1).any(dim=1)

    def _box(self, pos, height):
        """The cells a player's box overlaps, as MinecraftEnv._cells: at most 2 by 3 by 2."""
        x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
        y0, y2 = torch.floor(y + EPS), torch.floor(y + height - EPS)
        return (torch.stack((torch.floor(x - HW + EPS), torch.floor(x + HW - EPS)), dim=1),
                torch.stack((y0, torch.minimum(y0 + 1, y2), y2), dim=1),
                torch.stack((torch.floor(z - HW + EPS), torch.floor(z + HW - EPS)), dim=1))

    def _collides(self, pos, height):
        return self._any(self.solid, *self._box(pos, height))

    def _ground_within(self, dx, dz, depth):
        """As MinecraftEnv._ground_within: solid within `depth` below the feet,
        with the box moved sideways by (dx, dz)."""
        x, y, z = self.pos[:, 0] + dx, self.pos[:, 1], self.pos[:, 2] + dz
        hw = HW - 1e-7
        return self._any(self.solid,
                         torch.stack((torch.floor(x - hw), torch.floor(x + hw)), dim=1),
                         torch.stack((torch.floor(y - depth - 1e-7), torch.ceil(y) - 1), dim=1),
                         torch.stack((torch.floor(z - hw), torch.floor(z + hw)), dim=1))

    # ---------------------------------------------------------------- movement

    def _move(self, axis, d, who):
        """Move the players in `who` by d along one axis, stopping at the first
        solid block. Returns which of them hit one. As MinecraftEnv._move."""
        d = torch.where(who, d, torch.zeros_like(d))
        far = d.abs()
        parts = torch.where(far > 0.9, torch.ceil(far / 0.9), torch.ones_like(far))
        part = d / parts
        hit = torch.zeros_like(who)
        pos, hw = self.pos, HW
        for k in range(int(parts.max())):
            go = (part != 0) & ~hit & (parts > k)
            p = pos[:, axis] + torch.where(go, part, torch.zeros_like(part))
            pos[:, axis] = p
            stopped = go & self._collides(pos, self.height)
            if axis == 1:
                back = torch.where(d < 0, torch.floor(p) + 1.0, torch.floor(p + self.height) - self.height - EPS)
                self.on_ground |= stopped & (d < 0)
            else:
                back = torch.where(d > 0, torch.floor(p + hw) - hw - EPS, torch.floor(p - hw) + 1.0 + hw + EPS)
            pos[:, axis] = torch.where(stopped, back, p)
            hit |= stopped
        self.vel[:, axis] = torch.where(hit, torch.zeros_like(d), self.vel[:, axis])
        return hit

    def _back_off_from_edge(self, dx, dz, who):
        """As MinecraftEnv._back_off_from_edge, for the players in `who`."""
        def shorten(d):
            return torch.where(d.abs() <= EDGE_STEP, torch.zeros_like(d), d - torch.copysign(torch.full_like(d, EDGE_STEP), d))

        zero = torch.zeros_like(dx)
        while True:
            cut = who & (dx != 0) & ~self._ground_within(dx, zero, STEP_HEIGHT)
            if not cut.any():
                break
            dx = torch.where(cut, shorten(dx), dx)
        while True:
            cut = who & (dz != 0) & ~self._ground_within(zero, dz, STEP_HEIGHT)
            if not cut.any():
                break
            dz = torch.where(cut, shorten(dz), dz)
        while True:
            cut = who & (dx != 0) & (dz != 0) & ~self._ground_within(dx, dz, STEP_HEIGHT)
            if not cut.any():
                break
            dx, dz = torch.where(cut, shorten(dx), dx), torch.where(cut, shorten(dz), dz)
        return dx, dz

    def tick(self, turn, look, forward, strafe, jump, sprint, sneak, still=None):
        """One game tick for every player that is alive. As MinecraftEnv._tick
        without the clicks. turn, look: degrees. forward, strafe: -1, 0 or 1.
        jump, sprint, sneak: the keys, as booleans. All with one entry a player.
        Players in `still` are left as they are (their episode is over)."""
        alive = ~self.dead if still is None else ~self.dead & ~still
        before = {name: getattr(self, name).clone() for name in self.FIELDS}
        v, where = self.vel, torch.where

        self.yaw = torch.remainder(self.yaw + turn + 180.0, 360.0) - 180.0
        self.pitch = (self.pitch + look).clamp(-90.0, 90.0)
        angle = self.yaw * (math.pi / 180.0)
        s, c = torch.sin(angle), torch.cos(angle)

        v[v.abs() < MOMENTUM_CUTOFF] = 0.0

        self.sprinting = where((forward <= 0) | self.hit_wall, False, where(sprint & ~self.sneaking, True, self.sprinting))

        was_on_ground = self.on_ground
        delay = self.jump_delay - (self.jump_delay > 0).long()
        jumps = jump & was_on_ground & (delay == 0)
        self.jump_delay = where(~jump, 0, where(jumps, JUMP_COOLDOWN, delay))
        boost = jumps & self.sprinting
        v[:, 1] = where(jumps, JUMP_VELOCITY, v[:, 1])
        v[:, 0] = where(boost, v[:, 0] - s * SPRINT_JUMP_BOOST, v[:, 0])
        v[:, 2] = where(boost, v[:, 2] + c * SPRINT_JUMP_BOOST, v[:, 2])

        scale = where(self.sneaking, self._k(INPUT_SCALE * SNEAK_INPUT), self._k(INPUT_SCALE))
        forward, strafe = forward * scale, strafe * scale
        length = torch.hypot(forward, strafe)
        long = length > 1.0
        forward, strafe = where(long, forward / length, forward), where(long, strafe / length, strafe)
        accel = where(was_on_ground, self._k(GROUND_ACCEL), self._k(AIR_ACCEL))
        accel = where(self.sprinting, accel * SPRINT_MULTIPLIER, accel)
        key_x, key_z = strafe * c - forward * s, forward * c + strafe * s
        v[:, 0] += key_x * accel
        v[:, 2] += key_z * accel

        dx, dz = v[:, 0].clone(), v[:, 2].clone()
        held = sneak & (v[:, 1] <= 0.0) & alive
        if held.any():
            short = (self.fall_distance < STEP_HEIGHT) & self._ground_within(
                torch.zeros_like(dx), torch.zeros_like(dx), (STEP_HEIGHT - self.fall_distance).clamp(min=0.0))
            dx, dz = self._back_off_from_edge(dx, dz, held & (was_on_ground | short))

        x_before, y_before, z_before = self.pos[:, 0].clone(), self.pos[:, 1].clone(), self.pos[:, 2].clone()
        self.on_ground = torch.zeros_like(self.on_ground)
        self._move(1, v[:, 1].clone(), alive)
        z_first = dx.abs() < dz.abs()
        hit_z = self._move(2, dz, alive & z_first)
        hit_x = self._move(0, dx, alive)
        hit_z = hit_z | self._move(2, dz, alive & ~z_first)
        hit = hit_x | hit_z
        went_x, went_z = self.pos[:, 0] - x_before, self.pos[:, 2] - z_before
        keys, went = key_x * key_x + key_z * key_z, went_x * went_x + went_z * went_z
        cosine = (key_x * went_x + key_z * went_z) / torch.sqrt(keys * went)
        square = torch.acos(cosine.clamp(-1.0, 1.0)) >= MINOR_COLLISION
        self.hit_wall = hit & where((keys >= 1e-5) & (went >= 1e-5), square, True)

        y = self.pos[:, 1]
        self.fall_distance = self.fall_distance + (y_before - y).clamp(min=0.0)
        harm = torch.floor(self.fall_distance + 1e-6 - SAFE_FALL).clamp(min=0.0).long() * self.on_ground
        self.health = self.health - harm
        self.hurt = self.hurt + harm
        self.fall_distance = where(self.on_ground, 0.0, self.fall_distance)

        v[:, 1] = (v[:, 1] - GRAVITY) * DRAG_Y
        friction = where(was_on_ground, self._k(GROUND_FRICTION), self._k(AIR_FRICTION))
        v[:, 0] *= friction
        v[:, 2] *= friction

        self.sneaking = sneak | (self.sneaking & self._collides(self.pos, torch.full_like(self.height, PLAYER_HEIGHT)))
        self.height = where(self.sneaking, self._k(SNEAK_HEIGHT), self._k(PLAYER_HEIGHT))

        self.dead = self._any(self.lava, *self._box(self.pos, self.height)) | (y < -2.0) | (self.health <= 0)

        # A player that was dead (or still) before this tick stays as it was
        for name, old in before.items():
            new = getattr(self, name)
            setattr(self, name, where(alive if new.dim() == 1 else alive[:, None], new, old))

    # ------------------------------------------------------------- observation

    def eye(self):
        e = self.pos.clone()
        e[:, 1] += torch.where(self.sneaking, self._k(SNEAK_EYE_HEIGHT), self._k(EYE_HEIGHT))
        return e

    def look_vector(self):
        yaw, pitch = self.yaw * (math.pi / 180.0), self.pitch * (math.pi / 180.0)
        cp = torch.cos(pitch)
        return torch.stack((-torch.sin(yaw) * cp, -torch.sin(pitch), torch.cos(yaw) * cp), dim=1)

    def raycast(self):
        """The first solid block along each player's line of sight, within reach.
        Returns (hit, cell, distance). As MinecraftEnv.raycast: one cell
        boundary at a time, which takes at most 11 looks for a reach of 4.5."""
        o, d = self.eye(), self.look_vector()
        cell = torch.floor(o)
        up, down = d > 0, d < 0
        step = up.to(self.dtype) - down.to(self.dtype)
        inf = torch.full_like(d, math.inf)
        t_max = torch.where(up, (cell + 1 - o) / d, torch.where(down, (cell - o) / d, inf))
        t_delta = torch.where(up, 1.0 / d, torch.where(down, -1.0 / d, inf))
        t = torch.zeros_like(self.yaw)
        hit, live = torch.zeros_like(self.dead), torch.ones_like(self.dead)
        for _ in range(14):
            live = live & (t <= REACH)
            found = live & self._look(self.stone, cell[:, 0], cell[:, 1], cell[:, 2])
            hit, live = hit | found, live & ~found
            i = torch.argmin(t_max, dim=1, keepdim=True)
            go = live[:, None]
            t = torch.where(live, t_max.gather(1, i)[:, 0], t)
            t_max = torch.where(go, t_max.scatter_add(1, i, t_delta.gather(1, i)), t_max)
            cell = torch.where(go, cell.scatter_add(1, i, step.gather(1, i)), cell)
        return hit, cell, t

    def observation(self, target, after, goal):
        """What MinecraftEnv._get_obs gives, for every player: one row each.
        target, after  the point to head for and the one after it, (N, 3)
        goal           the goal block, (N, 3)"""
        angle = self.yaw * (math.pi / 180.0)
        s, c = torch.sin(angle), torch.cos(angle)
        fx, fz, lx, lz = -s, c, c, s
        vx, vy, vz = self.vel[:, 0], self.vel[:, 1], self.vel[:, 2]
        e = self.eye()
        r, n = target - e, after - e
        hit, cell, t = self.raycast()
        pitch = self.pitch * (math.pi / 180.0)
        to_goal = goal + 0.5 - e
        far = torch.sqrt((to_goal * to_goal).sum(dim=1))
        far = torch.where(far == 0, torch.ones_like(far), far)
        one, zero = torch.ones_like(s), torch.zeros_like(s)
        head = torch.stack((
            (vx * fx + vz * fz) / 0.25, vy / 0.25, (vx * lx + vz * lz) / 0.25,
            self.on_ground.to(self.dtype), self.sprinting.to(self.dtype), self.sneaking.to(self.dtype),
            s, c, torch.sin(pitch), torch.cos(pitch),
            (r[:, 0] * fx + r[:, 2] * fz) / 8.0, r[:, 1] / 8.0, (r[:, 0] * lx + r[:, 2] * lz) / 8.0,
            torch.sqrt((r * r).sum(dim=1)) / 16.0,
            (n[:, 0] * fx + n[:, 2] * fz) / 8.0, n[:, 1] / 8.0, (n[:, 0] * lx + n[:, 2] * lz) / 8.0,
            (self.look_vector() * to_goal).sum(dim=1) / far,
            (hit & (cell == goal).all(dim=1)).to(self.dtype), hit.to(self.dtype), torch.where(hit, t / REACH, one),
            zero, zero,                                   # mining progress, blocks to place: there are no clicks
            torch.remainder(self.pos[:, 0], 1.0), torch.remainder(self.pos[:, 2], 1.0)), dim=1)

        # The block grid, turned to the player's facing
        px, pz = self.pos[:, 0, None, None], self.pos[:, 2, None, None]
        wx = px + self._grid_a * fx[:, None, None] + self._grid_b * lx[:, None, None]
        wz = pz + self._grid_a * fz[:, None, None] + self._grid_b * lz[:, None, None]
        feet = torch.minimum(torch.floor(self.pos[:, 1] + EPS).long().clamp(min=-1), self.height_of[self.world])
        x, y, z = torch.floor(wx)[:, :, None, :], (feet[:, None] + self._grid_y)[:, None, :, None], torch.floor(wz)[:, :, None, :]
        grids = [self._look(blocks, x, y, z).flatten(1).to(torch.float32) for blocks in (self.solid, self.lava)]
        return torch.cat((head.to(torch.float32), *grids), dim=1).clamp_(-5.0, 5.0)


class BatchTerrain:
    """TerrainTask for many players at once: a pool of worlds, a pool of
    routes (a world and a goal in it, with the way there from every cell),
    and players that each follow one route. step() is MinecraftEnv.step().

    worlds, routes, players   sizes of the two pools, and how many players
    cells    the most places to stand a world may have
    starts   the most starting cells a route may have
    The rest are MinecraftEnv's and TerrainTask's options of the same names,
    but for two costs that only this trainer has (both 0 unless asked for):

    sneak_penalty    taken off the reward for each decision with the crouch key held
    facing_penalty   taken off for each decision the player ends with its back to its
                     waypoint; half of it when side-on, none when facing it"""

    def __init__(self, worlds, routes, players, size=(40, 48, 40), cells=8192, starts=4096, device="cpu", dtype=torch.float64,
                 action_repeat=2, max_steps=600, turn_bins=FINE_TURN_BINS, gamma=0.995, step_penalty=0.005,
                 reach=0.8, hard=0.5, seed=0, sneak_penalty=0.0, facing_penalty=0.0):
        self.players = p = BatchPlayers(worlds, size, players, device, dtype)
        self.n, self.device, self.dtype = players, p.device, dtype
        self.action_repeat, self.max_steps, self.gamma, self.step_penalty = action_repeat, max_steps, gamma, step_penalty
        self.reach, self.hard = reach, hard
        self.sneak_penalty, self.facing_penalty = sneak_penalty, facing_penalty
        dev = self.device
        self.cell = torch.full((worlds, *p.shape), -1, dtype=torch.int32, device=dev)     # the number of the cell with its feet there
        self.xyz = torch.zeros((worlds, cells, 3), dtype=dtype, device=dev)               # where each cell is
        self.cost = torch.full((routes, cells), math.inf, dtype=torch.float32, device=dev)
        self.left = torch.zeros((routes, cells), dtype=torch.float32, device=dev)
        self.sent = torch.zeros((routes, cells), dtype=torch.int32, device=dev)
        self.route_world = torch.zeros(routes, dtype=torch.long, device=dev)
        self.route_goal = torch.zeros(routes, dtype=torch.long, device=dev)
        self.starts = torch.zeros((routes, starts), dtype=torch.int32, device=dev)
        self.start_hops = torch.zeros((routes, starts), dtype=torch.float32, device=dev)
        self.start_count = torch.zeros(routes, dtype=torch.long, device=dev)
        zeros = lambda kind: torch.zeros(players, dtype=kind, device=dev)
        self.route, self.at, self.steps = zeros(torch.long), zeros(torch.long), zeros(torch.long)
        self.done, self.stranded = zeros(torch.bool), zeros(torch.bool)
        self.base, self.phi = zeros(dtype), zeros(dtype)
        self.goal = torch.zeros((players, 3), dtype=dtype, device=dev)
        self._turns = torch.tensor(turn_bins, dtype=dtype, device=dev)
        self._forward = torch.tensor(FORWARD_KEYS, dtype=dtype, device=dev)
        self._strafe = torch.tensor(STRAFE_KEYS, dtype=dtype, device=dev)
        self._rng = torch.Generator(device=dev).manual_seed(seed)

    # ------------------------------------------------------------------- pools

    def set_world(self, number, blocks, ground):
        """Put a world into the pool: its blocks and its Ground (pathfind.py)."""
        self.players.set_world(number, blocks)
        xyz = np.array(ground.xyz)
        assert len(xyz) <= self.xyz.shape[1], f"the world has {len(xyz)} places to stand; make `cells` larger"
        cell = np.full(self.players.shape, -1, dtype=np.int32)
        cell[xyz[:, 0] + 1, xyz[:, 1] + 1, xyz[:, 2] + 1] = np.arange(len(xyz))
        self.cell[number] = torch.as_tensor(cell, device=self.device)
        self.xyz[number, :len(xyz)] = torch.as_tensor(xyz, dtype=self.dtype, device=self.device)

    def set_route(self, number, world, routes, starts=()):
        """Put a route into the pool: a Routes (pathfind.py) of the world with
        that number, and the cells episodes on it may start from."""
        n = len(routes.cost)
        self.cost[number] = math.inf
        self.cost[number, :n] = torch.as_tensor(routes.cost, device=self.device)
        self.left[number, :n] = torch.as_tensor(routes.left, device=self.device)
        self.sent[number, :n] = torch.as_tensor(routes.sent, device=self.device)
        self.route_world[number], self.route_goal[number] = world, routes.goal
        starts = np.asarray(starts, dtype=np.int64)
        assert len(starts) <= self.starts.shape[1], f"the route has {len(starts)} cells to start from; make `starts` larger"
        self.start_count[number] = len(starts)
        if len(starts):
            # how many hops (and a quarter for each step up) the route from every cell has, nearest cells first
            weight = np.where(routes.kind >= HOP, 1.0, np.where(routes.kind == STEP, 0.25, 0.0))
            hops = np.zeros(n, dtype=np.float32)
            reached = np.flatnonzero(np.isfinite(routes.cost))
            for c in reached[np.argsort(routes.cost[reached], kind="stable")][1:]:
                hops[c] = weight[c] + hops[routes.next[c]]
            self.starts[number, :len(starts)] = torch.as_tensor(starts, dtype=torch.int32, device=self.device)
            self.start_hops[number, :len(starts)] = torch.as_tensor(hops[starts], device=self.device)

    @classmethod
    def of(cls, task, numbers, players, **options):
        """The worlds of a TerrainTask with those numbers, each with all its
        goals as routes, and players to play them. Call reset() to begin."""
        from .terrain import world
        numbers = list(numbers)
        made = [world(task.size, task.styles, task.weights, number, task.goals) for number in numbers]
        batch = cls(len(made), len(made) * task.goals, players, size=task.size, cells=max(len(m.ground.xyz) for m in made),
                    starts=max(len(m.starts(goal, *task.distance)) for m in made for goal in m.goals),
                    reach=task.reach, hard=task.hard, **options)
        for k, m in enumerate(made):
            batch.set_world(k, m.blocks, m.ground)
            for g, goal in enumerate(m.goals):
                batch.set_route(k * task.goals + g, k, m.routes(goal), m.starts(goal, *task.distance))
        return batch

    # ---------------------------------------------------------------- the task

    def _under(self):
        """The cell each player stands on, or -1. As Ground.under, except that
        of two cells exactly as near, which one is taken may differ."""
        p = self.players
        x, y, z = p.pos[:, 0], p.pos[:, 1], p.pos[:, 2]
        level = torch.round(y)
        X, Y, Z = p.size
        ok = ((y - level).abs() <= 1e-3) & (level >= 0) & (level <= Y)
        cx = torch.stack((torch.floor(x), torch.floor(x - 0.3), torch.floor(x + 0.3)), dim=1)
        cz = torch.stack((torch.floor(z), torch.floor(z - 0.3), torch.floor(z + 0.3)), dim=1)
        cells = p._look(self.cell, cx[:, :, None], level[:, None, None], cz[:, None, :]).long()
        inside = ((cx >= 0) & (cx < X))[:, :, None] & ((cz >= 0) & (cz < Z))[:, None, :]
        apart = (cx + 0.5 - x[:, None]).abs()[:, :, None] + (cz + 0.5 - z[:, None]).abs()[:, None, :]
        apart = torch.where((cells >= 0) & inside, apart, torch.full_like(apart, math.inf)).flatten(1)
        nearest = torch.argmin(apart, dim=1, keepdim=True)
        found = ok & torch.isfinite(apart.gather(1, nearest)[:, 0])
        return torch.where(found, cells.flatten(1).gather(1, nearest)[:, 0], torch.full_like(self.at, -1))

    def _update(self, who):
        """TerrainTask.update for the players in `who`."""
        p = self.players
        who = who & p.on_ground & ~self.done
        x, y, z = p.pos[:, 0], p.pos[:, 1], p.pos[:, 2]
        there = who & ((y - self.goal[:, 1]).abs() < 1e-6) & (torch.hypot(x - self.goal[:, 0] - 0.5, z - self.goal[:, 2] - 0.5) < self.reach)
        self.done = self.done | there
        here = self._under()
        moved = who & ~there & (here >= 0) & (here != self.at)
        lost = moved & torch.isinf(self.cost[self.route, here.clamp(min=0)])
        self.stranded = self.stranded | lost
        p.dead = p.dead | lost
        self.at = torch.where(moved & ~lost, here, self.at)

    def _points(self):
        """The waypoint each player is sent to and the one after it, as cells."""
        first = self.sent[self.route, self.at].long()
        return first, self.sent[self.route, first].long()

    def _where(self, cell):
        """The point a player stands at on that cell."""
        point = self.xyz[self.players.world, cell].clone()
        point[:, 0] += 0.5
        point[:, 2] += 0.5
        return point

    def potential(self):
        first, _ = self._points()
        gap = self.players.pos - self._where(first)
        return self.base - (torch.sqrt((gap * gap).sum(dim=1)) + self.left[self.route, first].to(self.dtype))

    def turned_away(self):
        """How far each player is turned from its waypoint: 0 facing it, 0.5 side-on, 1 with its back to it
        (0 too when it is within 0.3 blocks, where the direction means little)."""
        first, _ = self._points()
        gap = self._where(first) - self.players.pos
        far = torch.sqrt(gap[:, 0] * gap[:, 0] + gap[:, 2] * gap[:, 2])
        yaw = self.players.yaw * (math.pi / 180.0)
        along = (-torch.sin(yaw) * gap[:, 0] + torch.cos(yaw) * gap[:, 2]) / far.clamp(min=1e-6)
        return torch.where(far < 0.3, 0.0, (1.0 - along) / 2.0)

    def observation(self):
        first, second = self._points()
        return self.players.observation(self._where(first), self._where(second), self.goal)

    # ---------------------------------------------------------------- episodes

    def place(self, who, route, start, yaw):
        """Start an episode for the players in `who` (a mask): on that route,
        standing on that cell, facing that way. The three are (N,) tensors;
        only the entries of the players in `who` are used."""
        p = self.players
        world = self.route_world[route]
        p.world = torch.where(who, world, p.world)
        self.route, self.at = torch.where(who, route, self.route), torch.where(who, start, self.at)
        w = who[:, None]
        p.pos = torch.where(w, self._where(self.at), p.pos)
        rest = torch.zeros_like(p.vel)
        rest[:, 1] = RESTING_VY
        p.vel = torch.where(w, rest, p.vel)
        p.yaw, p.pitch = torch.where(who, yaw, p.yaw), torch.where(who, 0.0, p.pitch)
        p.fall_distance = torch.where(who, 0.0, p.fall_distance)
        p.height = torch.where(who, p._k(PLAYER_HEIGHT), p.height)
        for name in ("sprinting", "sneaking", "hit_wall", "dead"):
            setattr(p, name, getattr(p, name) & ~who)
        p.jump_delay, p.hurt = p.jump_delay * ~who, p.hurt * ~who
        p.health = torch.where(who, MAX_HEALTH, p.health)
        below = p.pos.clone()
        below[:, 1] -= 0.01
        p.on_ground = torch.where(who, p._collides(below, p.height), p.on_ground)
        self.done, self.stranded, self.steps = self.done & ~who, self.stranded & ~who, self.steps * ~who
        self.goal = torch.where(w, self.xyz[world, self.route_goal[route]], self.goal)
        self.base = torch.where(who, self.left[route, start].to(self.dtype).add(1.0).clamp(min=FAR), self.base)
        self.phi = torch.where(who, self.potential(), self.phi)

    def reset(self, who=None):
        """New episodes for the players in `who` (all of them if not given),
        drawn as TerrainTask.build draws them: a route with somewhere to start,
        six of its starting cells, and with chance `hard` the one of them whose
        route has the most hops, otherwise the first."""
        who = torch.ones_like(self.done) if who is None else who
        usable = torch.nonzero(self.start_count > 0)[:, 0]
        rand = lambda *shape: torch.rand(shape, generator=self._rng, device=self.device)
        route = usable[(rand(self.n) * len(usable)).long().clamp(max=len(usable) - 1)]
        count = self.start_count[route]
        drawn = (rand(self.n, 6) * count[:, None]).long().clamp(max=(count - 1)[:, None])
        hops = self.start_hops[route[:, None], drawn]
        pick = torch.where(rand(self.n) < self.hard, hops.argmax(dim=1), torch.zeros_like(route))
        start = self.starts[route[:, None], drawn].gather(1, pick[:, None])[:, 0].long()
        self.place(who, route, start, (rand(self.n) * 360.0 - 180.0).to(self.dtype))

    def step(self, actions, reset=True):
        """One decision for every player. actions: (N, 9) whole numbers, as
        MinecraftEnv's action. Returns the observation, the reward, and three
        masks: terminated, truncated, success. With reset, a player whose
        episode ended starts a new one and its observation is of that; the
        observation the old episode ended on is in self.last."""
        p, a = self.players, actions.long()
        keys = (self._turns[a[:, 7]], self._turns[a[:, 8]], self._forward[a[:, 0]], self._strafe[a[:, 1]],
                a[:, 2] > 0, a[:, 3] > 0, a[:, 4] > 0)
        p.hurt = torch.zeros_like(p.hurt)
        over = p.dead | self.done
        for _ in range(self.action_repeat):
            p.tick(*keys, still=over)
            self._update(~over)
            over = p.dead | self.done
        self.steps = self.steps + 1

        dead = p.dead
        success, terminated = self.done & ~dead, over
        reward = torch.where(dead, -Task.death_penalty, torch.where(success, Task.success_reward, 0.0)).to(self.dtype) - self.step_penalty
        reward = reward - torch.where(dead, 0, p.hurt) * Task.damage_penalty
        if self.sneak_penalty:
            reward = reward - keys[6] * self.sneak_penalty
        if self.facing_penalty:
            reward = reward - self.turned_away() * self.facing_penalty
        phi = self.potential()
        reward = torch.where(terminated, reward, reward + (self.gamma * phi - self.phi))
        self.phi = torch.where(terminated, self.phi, phi)
        truncated = ~terminated & (self.steps >= self.max_steps)
        obs = self.observation()
        if reset and (terminated | truncated).any():
            self.last = obs
            self.reset(terminated | truncated)
            obs = self.observation()
        return obs, reward, terminated, truncated, success
