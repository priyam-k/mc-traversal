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

So far this is the movement only: looking, walking, sprinting, jumping,
sneaking, collisions, fall damage, lava. Left out: breaking and placing
blocks, the observation, and the tasks. batch_check.py plays the same keys in
both and compares them.

The worlds are a pool, and each player has the number of the world it is in,
so many players can share one world and the blocks are stored once.
"""

import math

import numpy as np
import torch

from .mc_env import (AIR_ACCEL, AIR_FRICTION, DRAG_Y, EDGE_STEP, EPS, GRAVITY, GROUND_ACCEL, GROUND_FRICTION,
                     INPUT_SCALE, JUMP_COOLDOWN, JUMP_VELOCITY, LAVA, MAX_HEALTH, MINOR_COLLISION, MOMENTUM_CUTOFF,
                     PLAYER_HALF_WIDTH, PLAYER_HEIGHT, RESTING_VY, SAFE_FALL, SNEAK_HEIGHT, SNEAK_INPUT, SOLID,
                     SPRINT_JUMP_BOOST, SPRINT_MULTIPLIER, STEP_HEIGHT)

HW = PLAYER_HALF_WIDTH


class BatchPlayers:
    """worlds   how many worlds the pool holds
    size     (X, Y, Z) of the largest world. A smaller one sits in the corner
             at 0, 0, 0 with its side walls around it.
    players  how many players
    dtype    float64 gives MinecraftEnv's numbers; float32 is for speed"""

    def __init__(self, worlds, size, players, device="cpu", dtype=torch.float64):
        self.size, self.n, self.device, self.dtype = tuple(size), players, torch.device(device), dtype
        X, Y, Z = self.size
        # One cell of padding on every side, and lookups are clamped into it: beyond the sides is wall, above
        # and below is nothing, as MinecraftEnv._is_solid has it
        self.shape = (X + 2, Y + 2, Z + 2)
        self.solid = torch.zeros((worlds, *self.shape), dtype=torch.bool, device=self.device)
        self.lava = torch.zeros((worlds, *self.shape), dtype=torch.bool, device=self.device)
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
        self.solid[number] = torch.as_tensor(solid, device=self.device)
        self.lava[number] = torch.as_tensor(lava, device=self.device)

    def _any(self, blocks, xs, ys, zs):
        """For each player: is any of the cells (x, y, z), x from its row of xs
        and so on, set in `blocks` (solid or lava) of its world?"""
        SX, SY, SZ = self.shape
        xs = (xs.long() + 1).clamp_(0, SX - 1)
        ys = (ys.long() + 1).clamp_(0, SY - 1)
        zs = (zs.long() + 1).clamp_(0, SZ - 1)
        at = ((self.world[:, None, None, None] * SX + xs[:, :, None, None]) * SY + ys[:, None, :, None]) * SZ + zs[:, None, None, :]
        return blocks.flatten()[at.flatten(1)].any(dim=1)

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

    def tick(self, turn, look, forward, strafe, jump, sprint, sneak):
        """One game tick for every player that is alive. As MinecraftEnv._tick
        without the clicks. turn, look: degrees. forward, strafe: -1, 0 or 1.
        jump, sprint, sneak: the keys, as booleans. All with one entry a player."""
        alive = ~self.dead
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

        # A player that was dead before this tick stays as it was
        for name, old in before.items():
            new = getattr(self, name)
            setattr(self, name, where(alive if new.dim() == 1 else alive[:, None], new, old))
