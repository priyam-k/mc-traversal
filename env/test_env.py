"""Checks for MinecraftEnv. Run from the project folder with:
    uv run python -m env.test_env

The speed and jump figures tested here are the ones given on minecraft.wiki
(Player, Sprinting) and mcpk.wiki (Vertical Movement Formulas).
"""

import math
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from .demo import Demo, to_local, to_world
from .mc_env import AIR, DIAMOND, FINE_TURN_BINS, HEAD_SIZE, LAVA, RESTING_VY, STONE, MinecraftEnv
from .pathfind import KINDS, SIGHT, Explorer, Ground, plan
from .tasks import CORNER, TASKS, ChainTask, Task, jump_between
from .terrain import STYLES, make_terrain


class FlatTask(Task):
    """Fixed layout for physics tests: flat floor, player at (4.5, 1, 2.5)
    facing +Z, diamond at the far end. `setup` can add blocks."""

    def __init__(self, setup=None):
        self.setup = setup

    def build(self, env, rng):
        self._floor(env)
        far = env.size[2] - 2
        env.blocks[4, 1, far] = DIAMOND
        env.goal = (4, 1, far)
        self._spawn(env, 4, 2, 0.0)
        if self.setup:
            self.setup(env)

    def finished(self, env):
        return env.get_block(*env.goal) == AIR


def make(setup=None, **kwargs):
    """Environment with one tick per decision, for exact physics checks."""
    kwargs.setdefault("turn_bins", (-10.0, -1.0, 0.0, 1.0, 10.0))
    kwargs.setdefault("size", (16, 8, 16))
    env = MinecraftEnv(task=FlatTask(setup), action_repeat=1, max_steps=100_000, **kwargs)
    env.reset(seed=0)
    return env


def act(env, forward=0, strafe=0, jump=False, sprint=False, sneak=False, attack=False, use=False,
        turn=0.0, look=0.0):
    """Build an action. forward: 1 W, -1 S. strafe: 1 A, -1 D. turn/look in degrees per tick."""
    return np.array([
        {0: 0, 1: 1, -1: 2}[forward], {0: 0, 1: 1, -1: 2}[strafe],
        int(jump), int(sprint), int(sneak), int(attack), int(use),
        env.turn_bins.index(float(turn)), env.turn_bins.index(float(look)),
    ])


def speed_after(env, ticks, **keys):
    """Blocks per second along +Z after holding some keys for a while."""
    for _ in range(ticks):
        env.step(act(env, **keys))
    before = env.pos[2]
    env.step(act(env, **keys))
    return (env.pos[2] - before) * 20


def test_api():
    for task in TASKS:
        check_env(MinecraftEnv(task=task), skip_render_check=True)
    check_env(MinecraftEnv(task="parkour", grid_frame="agent"), skip_render_check=True)
    check_env(MinecraftEnv(task="parkour", grid="front", grid_frame="agent"), skip_render_check=True)
    env = MinecraftEnv(task="jump", size=(16, 8, 16), render_mode="rgb_array")
    env.reset(seed=1)
    assert env.render().shape == (16 * 24, 16 * 24, 3)
    assert env.action_space.nvec.tolist() == [3, 3, 2, 2, 2, 2, 2, 7, 7]
    full = MinecraftEnv(task="reach").observation_space.shape[0]
    front = MinecraftEnv(task="reach", grid="front", grid_frame="agent").observation_space.shape[0]
    assert full == HEAD_SIZE + 11 * 6 * 11 and front == HEAD_SIZE + 7 * 6 * 11


def test_seeding():
    a, b = MinecraftEnv(task="jump"), MinecraftEnv(task="jump")
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    assert np.array_equal(oa, ob)
    oc, _ = b.reset(seed=8)
    assert not np.array_equal(oa, oc)


def test_walk_and_sprint_speed():
    walk = speed_after(make(), 30, forward=1)
    assert abs(walk - 4.317) < 0.005, walk                    # wiki: 4.317 m/s
    env = make(size=(16, 8, 64))
    sprint = speed_after(env, 40, forward=1, sprint=True)
    assert abs(sprint - 5.612) < 0.005, sprint                # wiki: 5.612 m/s
    assert env.sprinting


def test_sprint_rules():
    env = make()
    env.step(act(env, sprint=True))                           # sprint key without W
    assert not env.sprinting
    env.step(act(env, forward=1, sprint=True))
    assert env.sprinting
    env.step(act(env, forward=1))                             # key released, W held: still sprinting
    assert env.sprinting
    env.step(act(env))                                        # W released
    assert not env.sprinting
    env.step(act(env, forward=-1, sprint=True))               # no sprinting backwards
    assert not env.sprinting

    def wall(env):
        env.fill(0, 16, 1, 3, 6, 7, STONE)
    env = make(wall)
    for _ in range(40):
        env.step(act(env, forward=1, sprint=True))
    assert not env.sprinting and env.pos[2] < 5.71            # running into a wall stops it


def test_glancing_wall_hit_keeps_sprint():
    # The game's "minor collision": a sprint survives a wall hit when the player ends up moving within
    # 8 degrees of where its keys point. A wall runs along +Z on the player's +X side.
    def wall(env):
        env.fill(5, 6, 1, 4, 0, 16, STONE)

    def slide(degrees, **options):
        env = make(wall, **options)
        for _ in range(degrees // 10):
            env.step(act(env, turn=-10.0))                    # turn left, toward the wall
        for _ in range(degrees % 10):
            env.step(act(env, turn=-1.0))
        for tick in range(40):
            env.step(act(env, forward=1, sprint=tick < 3))    # sprint started, then only W held
        assert abs(env.pos[0] - 4.7) < 1e-3 and env.pos[2] > 6, env.pos     # against the wall, sliding along it
        return env.sprinting

    assert slide(5)                                           # 5 degrees into the wall: still sprinting
    assert not slide(20)                                      # 20 degrees: the wall stops it
    assert not slide(5, minor_collision=False)                # the older rule: any contact stops it
    # head-on, the player does not move at all, and that is never a glancing hit
    env = make(lambda env: env.fill(0, 16, 1, 3, 6, 7, STONE))
    for _ in range(40):
        env.step(act(env, forward=1, sprint=True))
    assert not env.sprinting


def ledge(env):
    """Remove the floor from z = 8 on, leaving a drop out of the world."""
    env.fill(0, env.size[0], 0, 1, 8, env.size[2], AIR)


def test_sneak_speed_and_delay():
    env = make()
    sneak = speed_after(env, 30, forward=1, sneak=True)
    assert abs(sneak - 1.295) < 0.005, sneak                  # wiki: 1.295 m/s
    assert env.sneaking and env.height == 1.5
    assert abs(env.eye()[1] - (env.pos[1] + 1.27)) < 1e-9
    assert env._get_obs()[5] == 1.0

    # The slow-down starts one tick after the key goes down, and ends one
    # tick after it comes up
    a, b = make(), make()
    a.step(act(a, forward=1))
    b.step(act(b, forward=1, sneak=True))
    assert a.pos[2] == b.pos[2] and b.sneaking and not a.sneaking
    a.step(act(a, forward=1))
    b.step(act(b, forward=1))                                 # released, but still slow this tick
    assert b.pos[2] < a.pos[2] and not b.sneaking and b.height == 1.8


def test_sneak_stops_at_an_edge():
    env = make(ledge)
    for _ in range(200):
        env.step(act(env, forward=1, sneak=True))
    # Stops with the middle of the body past the edge and the box still on it
    assert env.on_ground and env.pos[1] == 1.0 and not env.dead
    assert 8.25 < env.pos[2] < 8.3, env.pos
    assert env.vel[2] > 0.02                                  # the speed is kept, only the move is cut

    # It works from the tick the key is pressed, at walking speed too
    env = make(ledge)
    while env.pos[2] < 8.1:
        env.step(act(env, forward=1))
    for _ in range(20):
        env.step(act(env, forward=1, sneak=True))
    assert env.on_ground and env.pos[1] == 1.0 and env.pos[2] < 8.3

    # A diagonal walk into a corner stops on both axes
    def corner(env):
        ledge(env)
        env.fill(0, 4, 0, 1, 0, env.size[2], AIR)
    env = make(corner)
    for _ in range(300):
        env.step(act(env, forward=1, strafe=-1, sneak=True))  # +Z and -X
    assert env.on_ground and 8.25 < env.pos[2] < 8.3 and 3.7 < env.pos[0] < 3.75, env.pos

    # Without sneak the same walk falls off
    env = make(ledge)
    for _ in range(200):
        _, _, terminated, _, info = env.step(act(env, forward=1))
        if terminated:
            break
    assert info["dead"]


def test_sneak_does_not_hold_a_jump():
    env = make(ledge)
    for _ in range(200):
        env.step(act(env, forward=1, sneak=True))
    z = env.pos[2]
    env.step(act(env, forward=1, sneak=True, jump=True))      # moving up: the edge rule is off
    assert env.pos[1] > 1.0 and env.pos[2] > z + 0.02
    for _ in range(40):
        _, _, terminated, _, info = env.step(act(env, forward=1, sneak=True))
        if terminated:
            break
    assert info["dead"]                                       # jumped off the edge


def test_sneak_and_sprint():
    env = make(size=(16, 8, 64))
    env.step(act(env, forward=1, sneak=True))
    for _ in range(5):
        env.step(act(env, forward=1, sprint=True, sneak=True))
    assert env.sneaking and not env.sprinting                 # cannot start a sprint while crouched
    env = make(size=(16, 8, 64))
    for _ in range(5):
        env.step(act(env, forward=1, sprint=True))
    for _ in range(5):
        env.step(act(env, forward=1, sneak=True))
    assert env.sneaking and env.sprinting                     # but crouching does not end one


def test_sneak_height():
    def roof(env):
        env.fill(0, env.size[0], 3, 4, 0, env.size[2], STONE)   # two blocks of headroom

    def peak(sneak):
        env = make(roof)
        env.step(act(env, sneak=sneak))
        top = 0.0
        for _ in range(12):
            env.step(act(env, sneak=sneak, jump=True))
            top = max(top, env.pos[1])
        return top - 1.0

    assert abs(peak(False) - 0.2) < 1e-3                      # 1.8 tall: head hits the roof
    assert abs(peak(True) - 0.5) < 1e-3                       # 1.5 tall: rises higher

    # Let go of sneak high under the roof: no room to stand, so still crouched
    env = make(roof)
    env.step(act(env, sneak=True))
    env.step(act(env, sneak=True, jump=True))
    env.step(act(env, sneak=True))
    env.step(act(env))
    assert env.pos[1] > 1.2 and env.sneaking and env.height == 1.5
    for _ in range(15):
        env.step(act(env))
    assert env.on_ground and not env.sneaking and env.height == 1.8


def test_diagonal_input_is_2_percent_stronger():
    """The quirk behind 45-degree strafes: W+A accelerates 1/0.98 times as
    hard as W alone."""
    straight = make(size=(64, 8, 64))
    for _ in range(40):
        straight.step(act(straight, forward=1))
    diagonal = make(size=(64, 8, 64))
    for _ in range(40):
        diagonal.step(act(diagonal, forward=1, strafe=1))
    v_straight = np.hypot(straight.vel[0], straight.vel[2])
    v_diagonal = np.hypot(diagonal.vel[0], diagonal.vel[2])
    assert abs(v_diagonal / v_straight - 1 / 0.98) < 1e-6, v_diagonal / v_straight


def test_jump_height_and_air_time():
    env = make()
    env.step(act(env))
    env.step(act(env, jump=True))
    top, air_ticks = env.pos[1], 1
    while not env.on_ground:
        env.step(act(env))
        top = max(top, env.pos[1])
        air_ticks += 1
    assert abs((top - 1.0) - 1.2522) < 0.0005, top - 1.0      # wiki: about 1.2522 blocks
    assert air_ticks == 12, air_ticks                         # mcpk: 12 ticks for a flat jump
    assert abs(env.pos[1] - 1.0) < 1e-9


def hop_speed(env, hops=20):
    """Average blocks per second over repeated sprint jumps with jump held."""
    keys = dict(forward=1, sprint=True, jump=True)
    landings = []
    was_on_ground = True
    while len(landings) < hops:
        env.step(act(env, **keys))
        if env.on_ground and not was_on_ground:
            landings.append((env.steps, env.pos[2]))
        was_on_ground = env.on_ground
    (t0, z0), (t1, z1) = landings[5], landings[-1]
    return (z1 - z0) / (t1 - t0) * 20, (t1 - t0) / (len(landings) - 6)


def test_sprint_jumping():
    env = make(size=(16, 8, 400))
    speed, period = hop_speed(env)
    assert abs(speed - 7.127) < 0.01, speed                   # wiki: 7.127 m/s
    assert period == 12, period


def test_head_hitter():
    """Sprint jumping under a ceiling two blocks above the floor: the ceiling
    cancels the upward speed, so the player lands after 3 ticks instead of 12,
    and the 10-tick jump cooldown then sets the rhythm. (The resulting speed
    is not checked against a published figure; none was found.)"""
    def ceiling(env):
        env.fill(0, 16, 3, 4, 0, env.size[2], STONE)
    env = make(ceiling, size=(16, 8, 400))
    for _ in range(30):
        env.step(act(env, forward=1, sprint=True))
    env.step(act(env, forward=1, sprint=True, jump=True))
    air_ticks = 1
    while not env.on_ground:
        env.step(act(env, forward=1, sprint=True, jump=True))
        air_ticks += 1
    assert air_ticks == 3, air_ticks                          # mcpk: 3 ticks under a 2-block ceiling
    speed, period = hop_speed(env)
    assert period == 10, period
    assert speed > 5.612, speed                               # faster than plain sprinting


def test_wall_blocks_and_jump_clears():
    def wall(env):
        env.fill(0, 16, 1, 2, 5, 6, STONE)

    env = make(wall)
    for _ in range(80):
        env.step(act(env, forward=1))
    assert env.pos[2] < 5.0 - 0.29, env.pos                   # stopped at the wall

    env = make(wall)
    for _ in range(80):
        env.step(act(env, forward=1, jump=True))
    assert env.pos[2] > 6.3, env.pos                          # got over it


def test_side_walls():
    env = make()
    for _ in range(200):
        env.step(act(env, forward=-1, strafe=1))
    assert 0.29 < env.pos[2] < 0.31 and 15.69 < env.pos[0] < 15.71, env.pos


def cross_trench(width, sprint, jump_from):
    """Run at a lava trench starting at z=10 and jump once past `jump_from`.
    Returns True if the player ends up on the far side."""
    def trench(env):
        env.fill(0, 16, 0, 1, 10, 10 + width, LAVA)
    env = make(trench, size=(16, 8, 32))
    for _ in range(120):
        jump = jump_from is not None and env.pos[2] > jump_from and env.pos[2] < 10.5
        _, _, terminated, _, info = env.step(act(env, forward=1, sprint=sprint, jump=jump))
        if terminated:
            return False
    return env.pos[2] > 10 + width + 0.3


def test_trench():
    assert not cross_trench(1, sprint=False, jump_from=None)  # walking in is fatal
    assert cross_trench(1, sprint=False, jump_from=9.5)
    assert cross_trench(2, sprint=False, jump_from=10.0)      # needs a jump from the edge
    assert not cross_trench(3, sprint=False, jump_from=10.0)  # too far at walking speed
    assert cross_trench(3, sprint=True, jump_from=10.0)
    # Four blocks needs speed carried over from an earlier jump; a plain
    # sprinting run-up falls just short.
    assert not cross_trench(4, sprint=True, jump_from=10.0)


def test_raycast_and_mining():
    def block_ahead(env):
        env.blocks[4, 2, 5] = DIAMOND                         # eye level, 2 blocks ahead
        env.goal = (4, 2, 5)

    env = make(block_ahead)
    hit = env.raycast()
    assert hit is not None and hit[0] == (4, 2, 5) and hit[1] == (0, 0, -1)
    assert abs(hit[2] - 2.5) < 1e-9

    for _ in range(env.break_ticks):
        assert env.get_block(4, 2, 5) == DIAMOND
        _, reward, terminated, _, info = env.step(act(env, attack=True))
    assert env.get_block(4, 2, 5) == AIR and terminated and info["is_success"]
    assert reward > 9

    env = make(block_ahead)                                   # looking away resets progress
    for _ in range(5):
        env.step(act(env, attack=True))
    assert env.mine_progress == 5
    for _ in range(3):
        env.step(act(env, turn=10, attack=True))
    assert env.mine_progress == 0 and env.get_block(4, 2, 5) == DIAMOND


def test_turning():
    env = make()
    for _ in range(9):
        env.step(act(env, turn=10))                           # 9 ticks * 10 degrees
    assert abs(env.yaw - 90.0) < 1e-9
    look = env.look_vector()
    assert abs(look[0] + 1.0) < 1e-9 and abs(look[2]) < 1e-9   # yaw 90 faces -X
    for _ in range(20):
        env.step(act(env, look=10))
    assert env.pitch == 90.0


def test_placing():
    def give(env):
        env.inventory = 2

    env = make(give)
    for _ in range(5):
        env.step(act(env, look=10))                           # look 50 degrees down
    hit = env.raycast()
    assert hit is not None and hit[1] == (0, 1, 0)            # top face of the floor
    target = (hit[0][0], hit[0][1] + 1, hit[0][2])
    env.step(act(env, use=True))
    assert env.get_block(*target) == STONE and env.inventory == 1


def test_agent_frame_grid():
    """With grid_frame="agent" the block straight ahead lands in the same
    grid cell whichever way the player faces."""
    def pillars(env):
        env.blocks[4, 1, 5] = STONE                           # 3 blocks toward +Z
        env.blocks[1, 1, 2] = LAVA                            # 3 blocks toward -X
    for frame in ("agent", "world"):
        env = make(pillars, grid_frame=frame)
        r = env.view_radius
        def cell(ahead, left):
            grid = env._get_obs()[HEAD_SIZE:].reshape(env._grid_shape)
            return grid[ahead + r, env.view_down, left + r]   # the layer at foot height
        if frame == "agent":
            assert cell(3, 0) == 1.0                          # stone ahead
            assert cell(0, -3) == -1.0                        # facing +Z, -X is to the right
            for _ in range(9):
                env.step(act(env, turn=10))                   # now facing -X
            assert cell(3, 0) == -1.0                         # lava ahead
            assert cell(0, 3) == 1.0                          # stone to the left
        else:
            assert cell(0, 3) == 1.0 and cell(-3, 0) == -1.0  # (x, z) offsets, any facing


def test_shaping_reward():
    env = make()
    total = sum(env.step(act(env, forward=1))[1] for _ in range(40))
    assert total > 0                                          # moving toward the goal pays
    env = make()
    total = sum(env.step(act(env, forward=-1))[1] for _ in range(40))
    assert total < 0


def test_shaping_modes():
    """Reward for one decision of standing still, and of walking forward."""
    def first_rewards(shaping):
        env = make(shaping=shaping)
        still = env.step(act(env))[1]
        env = make(shaping=shaping)
        for _ in range(10):
            moving = env.step(act(env, forward=1))[1]
        return still, moving
    still, moving = first_rewards("discounted")
    assert still < -0.1 and moving > 0                        # waiting is costly
    still, moving = first_rewards("difference")
    assert abs(still + 0.01) < 1e-9 and moving > 0.1          # waiting costs only the step penalty
    still, moving = first_rewards("none")
    assert abs(still + 0.01) < 1e-9 and abs(moving + 0.01) < 1e-9


def neo_env(neo=1, **kwargs):
    """NeoTask with the agent's real settings (4 ticks per decision, default
    turn bins). Returns the env, the path's x, its first z and the wall's first z."""
    env = MinecraftEnv(task="neo", task_kwargs={"neo": neo}, **kwargs)
    env.reset(seed=0)
    return env, *env.task.layout(env)


def test_neo_layout():
    for name, kwargs, neo in [("neo", None, 1), ("neo2", None, 2), ("neo3", None, 3), ("neo", {"neo": 2}, 2)]:
        env = MinecraftEnv(task=name, task_kwargs=kwargs)
        env.reset(seed=0)
        assert env.task.neo == neo
        x, z0, wall0 = env.task.layout(env)
        length = env.task.length                # "neo3" has a longer path for a 6-block run-up
        assert length == (15 if name == "neo3" else 10)
        assert (x, z0, wall0) == ((16, 8, 14) if name == "neo3" else (16, 11, 15))
        path = [(x, 0, z) for z in range(z0, z0 + length)]
        wall = [(x, y, z) for y in (1, 2, 3) for z in range(wall0, wall0 + neo)]
        goal = (x, 1, z0 + length - 1)
        stone = np.argwhere(env.blocks == STONE)
        assert sorted(map(tuple, stone.tolist())) == sorted(path + wall)   # nothing else is solid
        assert np.argwhere(env.blocks == DIAMOND).tolist() == [list(goal)] and env.goal == goal
        floor = env.blocks[:, 0, :]
        assert (floor == LAVA).sum() == 32 * 32 - length              # lava under and beside everything
        assert (env.blocks[:, 1:, :] == LAVA).sum() == 0
        assert wall0 - z0 >= 3 and goal[2] - (wall0 + neo) >= 3   # run-up and landing room
        assert env.pos == [x + 0.5, 1.0, z0 + 0.5] and env.yaw == 0.0 and env.on_ground
        again = MinecraftEnv(task=name, task_kwargs=kwargs)
        again.reset(seed=123)
        assert np.array_equal(env.blocks, again.blocks)           # same layout whatever the seed

    for bad in (dict(task_kwargs={"neo": 7}), dict(task_kwargs={"height": 1}),
                dict(size=(32, 3, 32)), dict(size=(32, 8, 10))):
        try:
            MinecraftEnv(task="neo", **bad).reset(seed=0)
        except AssertionError:
            continue
        raise AssertionError(f"expected {bad} to be rejected")


def test_neo_wall_blocks():
    """Going straight at the wall never gets past it: walking, sprinting,
    jumping or sprint jumping."""
    for neo in (1, 2, 3):
        for keys in (dict(), dict(sprint=True), dict(jump=True), dict(sprint=True, jump=True)):
            env, x, z0, wall0 = neo_env(neo)
            for _ in range(60):
                _, _, terminated, truncated, info = env.step(act(env, forward=1, **keys))
                assert not terminated and not info["is_success"] and not info["dead"]
                assert env.pos[2] < wall0 - 0.29 and env.pos[1] < 2.3, env.pos
            assert abs(env.pos[0] - (x + 0.5)) < 1e-9             # still on the path


def test_neo_lava():
    for strafe in (1, -1):
        env, x, z0, wall0 = neo_env()
        for _ in range(20):
            _, reward, terminated, _, info = env.step(act(env, strafe=strafe))
            if terminated:
                break
        assert terminated and info["dead"] and not info["is_success"] and reward < -4


def chain_env(**task_kwargs):
    return MinecraftEnv(task="chain", task_kwargs=task_kwargs, action_repeat=1, grid="front", grid_frame="agent")


def put_on(env, pad, corner=False):
    """Stand the player on a platform: its middle, or its first corner."""
    x0, x1, z0, z1, y = pad
    env.pos = [x0 + 0.5, y + 1.0, z0 + 0.5] if corner else [(x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2]
    env.vel = [0.0, RESTING_VY, 0.0]
    env.on_ground = True


def test_chain_layout():
    env = chain_env()
    seen_sizes, seen_rises, seen_jumps = set(), set(), set()
    for seed in range(300):
        env.reset(seed=seed)
        pads = env.task.pads
        X, Y, Z = env.size
        assert 3 <= len(pads) - 1 <= 6 and len(env.waypoints) == len(pads)
        seen_jumps.add(len(pads) - 1)
        assert env.on_ground and env.task._standing_on(env, pads[0])
        for k, (x0, x1, z0, z1, y) in enumerate(pads):
            assert 1 <= x0 <= x1 <= X - 2 and 1 <= z0 <= z1 <= Z - 2 and 0 <= y <= Y - 2
            assert np.all(env.blocks[x0:x1 + 1, y, z0:z1 + 1] == STONE)
            size = (x1 - x0 + 1, z1 - z0 + 1)
            if k in (0, len(pads) - 1):
                assert size == (3, 3)
            else:
                assert size[0] in (1, 2) and size[1] in (1, 2)
                seen_sizes.add(tuple(sorted(size)))
        for a, b in zip(pads, pads[1:]):
            rise = b[4] - a[4]
            gap_x = max(b[0] - a[1], a[0] - b[1]) - 1        # air between them along x (negative: they overlap)
            gap_z = max(b[2] - a[3], a[2] - b[3]) - 1
            gap = max(gap_x, gap_z)
            assert min(gap_x, gap_z) < 0, "consecutive platforms must line up"
            assert rise in (-1, 0, 1) and 1 <= gap <= {1: 2, 0: 3, -1: 3}[rise], (seed, a, b)
            seen_rises.add(rise)
        for i, a in enumerate(pads):                         # no two platforms touch or sit over each other
            for b in pads[i + 1:]:
                assert b[0] > a[1] + 1 or a[0] > b[1] + 1 or b[2] > a[3] + 1 or a[2] > b[3] + 1, (seed, a, b)
        gx, gy, gz = env.goal
        assert env.get_block(gx, gy, gz) == DIAMOND and env.waypoints[-1] == (gx + 0.5, float(gy), gz + 0.5)
    assert seen_sizes == {(1, 1), (1, 2), (2, 2)} and seen_rises == {-1, 0, 1} and seen_jumps == {3, 4, 5, 6}


def test_chain_waypoints():
    env = chain_env()
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        pads, last = env.task.pads, len(env.task.pads) - 1
        assert env.waypoint_index == 0

        # The observation points at the current waypoint, then the next one
        e, yaw = env.eye(), math.radians(env.yaw)
        for slot, point in ((10, env.waypoints[0]), (14, env.waypoints[1])):
            rel = [point[i] - e[i] for i in range(3)]
            forward = -rel[0] * math.sin(yaw) + rel[2] * math.cos(yaw)
            left = rel[0] * math.cos(yaw) + rel[2] * math.sin(yaw)
            assert np.allclose(obs[slot:slot + 3], [forward / 8, rel[1] / 8, left / 8], atol=1e-5)

        for k in range(1, last + 1):
            put_on(env, pads[k], corner=(k == last))         # the diamond is in the middle of the last one
            before = env.task.potential(env)
            _, reward, terminated, _, info = env.step(act(env))
            assert env.waypoint_index == k and not terminated
            assert env.target() == env.waypoints[k] and env.target(1) == env.waypoints[min(k + 1, last)]
            if k < last:
                # Landing on the waypoint itself: the distance left is the same
                # before and after the target moves on, so nothing jumps
                assert abs(env.task.potential(env) - before) < 1e-6
            else:
                # On the last platform, in a corner: the target is now the
                # diamond, and it is too far away to count yet
                assert env.target() == env.waypoints[-1] and env.task.potential(env) >= before - 1e-6

        # Standing next to the diamond finishes the course
        gx, gy, gz = env.goal
        env.pos = [gx + 0.5, float(gy), gz - 0.35]
        _, reward, terminated, _, info = env.step(act(env))
        assert terminated and info["is_success"] and reward > 9 and env.waypoint_index == last + 1

        # Landing off the middle can only shorten the route, never lengthen it
        env.reset(seed=seed)
        put_on(env, pads[1], corner=True)
        before = env.task.potential(env)
        env.step(act(env))
        assert env.waypoint_index == 1 and env.task.potential(env) >= before - 1e-6

        # Landing further along the chain skips the waypoints in between
        env.reset(seed=seed)
        put_on(env, pads[2])
        env.step(act(env))
        assert env.waypoint_index == 2

        # Being in the air over a platform does not count
        env.reset(seed=seed)
        put_on(env, pads[1])
        env.pos[1] += 0.5
        env.on_ground = False
        env._tick(0.0, 0.0, 0, 0, False, False, False, False, False)
        env.task.update(env)
        assert env.waypoint_index == 0


def test_chain_respawn():
    for name in ("chain", "neos"):
        env = MinecraftEnv(task=name, grid="front", grid_frame="agent")
        for seed in range(20):
            env.reset(seed=seed)
            task, blocks = env.task, env.blocks.copy()
            for reached in range(len(task.pads)):                # 0: still on the start pad
                env.waypoint_index, env.dead, env.steps = reached, True, 50
                env.pos, env.sprinting = [1.5, 0.2, 1.5], True
                obs = env.respawn()
                x0, x1, z0, z1, y = task.pads[reached]
                assert x0 < env.pos[0] < x1 + 1 and z0 < env.pos[2] < z1 + 1 and env.pos[1] == y + 1.0
                assert not env._collides(*env.pos)                # not inside the diamond on the last platform
                assert not env.dead and env.on_ground and not env.sprinting and env.steps == 0
                assert env.waypoint_index == reached and np.array_equal(env.blocks, blocks)
                assert obs.shape == env.observation_space.shape and np.all(np.isfinite(obs))
                _, _, terminated, _, info = env.step(act(env))
                assert not terminated and not info["dead"] and env.waypoint_index == reached
    env = MinecraftEnv(task="climb", grid="front", grid_frame="agent")
    env.reset(seed=0)
    try:
        env.respawn()
        assert False, "a task without waypoints cannot respawn"
    except ValueError:
        pass


def test_player_state_restores_a_run():
    # Save the state in the middle of a run, carry on, then go back: the same keys give the same run
    env = chain_env()
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(200):                                     # some way into a jump, with a jump cooldown running
        env._tick(1.0, 0.0, 1, 0, True, True, False, False, False)
        if not env.on_ground and env.jump_delay > 0:
            break
    saved = env.player_state()
    keys = [(float(rng.choice([-3.0, 0.0, 3.0])), int(rng.integers(-1, 2)), int(rng.integers(-1, 2)),
             bool(rng.integers(2)), bool(rng.integers(2)), bool(rng.integers(2))) for _ in range(12)]

    def run():
        path = []
        for turn, forward, strafe, jump, sprint, sneak in keys:
            env._tick(turn, 0.0, forward, strafe, jump, sprint, sneak, False, False)
            path.append((*env.pos, *env.vel, env.yaw, env.on_ground, env.sprinting, env.sneaking, env.jump_delay))
        return path

    first = run()
    env.set_player_state(saved)
    assert env.player_state() == saved and env.player_state()["pos"] is not saved["pos"]
    assert run() == first


def neo3_env(task="neo3only"):
    return MinecraftEnv(task=task, action_repeat=2, turn_bins=FINE_TURN_BINS, grid="front", grid_frame="agent")


def test_demo_frame():
    # A state measured from the wall and put back is the same state, in every direction and mirrored twice
    env = neo3_env()
    ways = set()
    for seed in range(40):
        env.reset(seed=seed)
        wall, way = env.task.walls[0], env.task.ways[0]
        ways.add(way)
        env.pos[0] += 0.21
        env.vel, env.yaw, env.fall_distance, env.jump_delay = [0.1, 0.3, -0.2], 33.0, 0.4, 7
        row = to_local(env, wall, way)
        back = to_world(row, wall, way)
        for k, v in env.player_state().items():
            assert np.allclose(back[k], v, atol=1e-12), (k, back[k], v)
        mirrored = to_world(row, wall, way, mirror=True)
        env.set_player_state(mirrored)
        again = to_local(env, wall, way)
        assert np.allclose(again[[1, 4, 6]], -row[[1, 4, 6]]) and np.allclose(np.delete(again, [1, 4, 6]), np.delete(row, [1, 4, 6]))
    assert ways == {(1, 0), (-1, 0), (0, 1), (0, -1)}


def test_demo_neo3_clears_from_any_point():
    # The recorded 3-block neo, dropped onto a generated course at any point of
    # the run, in each direction and mirrored: its own keys still clear the wall
    demo = Demo.load("neo3")
    assert demo.wall_len == 3 and demo.ticks == 2
    env = neo3_env()
    seen = set()
    for seed in range(40):
        env.reset(seed=seed)
        wall, way = env.task.walls[0], env.task.ways[0]
        mirror = seed % 2 == 1
        if (way, mirror) in seen:
            continue
        seen.add((way, mirror))
        for start in range(0, len(demo) - 1, 3):
            env.reset(seed=seed)
            demo.place(env, wall, way, start, mirror)
            beside = False
            for i in range(start, len(demo) - 1):
                _, _, terminated, _, info = env.step(demo.action(env, i, mirror))
                assert not terminated and not info["dead"], (seed, start, i)
                along, left = to_local(env, wall, way)[:2]
                beside = beside or (0.0 < along < 3.0 and abs(left) > 0.8)
            end = to_local(env, wall, way)
            assert np.allclose(end[:3] * [1, -1 if mirror else 1, 1], demo.states[-1][:3], atol=1e-6), (seed, start, end[:3])
            assert env.on_ground and env.waypoint_index == 1 and (beside or start > len(demo) - 8)
    assert len(seen) == 8


def test_demo_has_no_lookalike_states():
    # The policy picks keys from the state alone, so the demo must not hold two states that
    # look the same but press different keys (holding W against the wall, a string of waits)
    demo = Demo.load("neo3")
    seen = list(range(11))                                    # place, speed, facing and the flags in the observation
    for i in range(len(demo) - 1):
        for j in range(i + 1, len(demo) - 1):
            if not np.array_equal(demo.keys[i], demo.keys[j]):
                assert np.abs(demo.states[i][seen] - demo.states[j][seen]).max() > 0.02, (i, j)


def test_neo_back_task():
    demo = Demo.load("neo3")
    env = neo3_env("neo3back")
    env.call_task("set_demo_start", len(demo) - 1, 0.0)       # every episode at the chosen point; spread is tested below
    assert env.call_task("demo_points") == len(demo) == 44
    sides = set()
    for seed in range(10):
        _, info = env.reset(seed=seed)                        # by default: the end of the run, just landed
        task = env.task
        assert info["demo_start"] == len(demo) - 1 and task.kinds == ["start", "neo"]
        row = to_local(env, task.walls[0], task.ways[0])
        sides.add(float(np.sign(row[1])))
        assert np.allclose(np.abs(row), np.abs(demo.states[-1]), atol=1e-9)
        assert env.on_ground and env.waypoint_index == 0 and not env._collides(*env.pos)
        _, _, terminated, _, info = env.step(act(env))
        assert not terminated and env.waypoint_index == 1 and info["demo_start"] == len(demo) - 1
    assert sides == {-1.0, 1.0}
    env.call_task("set_demo_start", 0)                        # the start of the run: on the run-up, facing the wall
    env.reset(seed=0)
    row = to_local(env, env.task.walls[0], env.task.ways[0])
    assert np.allclose(row[:2], [-3.5, 0.0]) and row[6] == 0.0 and env.on_ground and env.waypoint_index == 0
    env.call_task("set_demo_start", 999)
    assert env.task.demo_start == len(demo) - 1

    # From every start point, through reset(): the state is the demo's own, and its keys
    # still clear the wall. One point is the landing of the first jump, where the player has
    # slid just past the path's edge but still counts as on the ground and has to jump.
    assert sum(1 for s in demo.states if s[8] == 1 and abs(s[1]) > 0.8) == 1
    for start in range(len(demo) - 1):
        env.call_task("set_demo_start", start)
        env.reset(seed=start)
        task = env.task
        wall, way, mirror = task.walls[0], task.ways[0], task.mirrored
        assert env.on_ground == bool(demo.states[start][8]), start
        for i in range(start, len(demo) - 1):
            _, _, terminated, _, info = env.step(demo.action(env, i, mirror))
            assert not terminated and not info["dead"], (start, i)
        assert env.on_ground and env.waypoint_index == 1, start

    # With spread, about that share of episodes start from a random later point
    env.call_task("set_demo_start", 30, 0.5)
    placed = [env.reset(seed=seed)[1]["demo_start"] for seed in range(300)]
    assert 120 < placed.count(30) < 180 and min(placed) == 30 and max(placed) == len(demo) - 1
    assert len(set(placed)) > 12
    env.call_task("set_demo_start", len(demo) - 1, 0.5)       # nothing later than the last point
    assert {env.reset(seed=seed)[1]["demo_start"] for seed in range(20)} == {len(demo) - 1}

    # In the mix only its own episodes are marked, and the start point reaches it through the mix
    env = neo3_env("mixback")
    assert env.call_task("demo_points") == len(demo)
    env.call_task("set_demo_start", 5, 0.0)
    marks = [env.reset(seed=seed)[1].get("demo_start") for seed in range(40)]
    assert set(marks) == {None, 5} and 10 < marks.count(5) < 30
    assert MinecraftEnv(task="chain").call_task("demo_points") == 0


def test_chain_skip():
    env = chain_env(skip=0.5, jumps=6)
    fewer = 0
    for seed in range(100):
        env.reset(seed=seed)
        pads, targets = env.task.pads, env.task._targets
        assert targets[-1] == pads[-1] and len(env.waypoints) - 1 == len(targets) <= 6
        fewer += len(targets) < 6
        kept = [0] + [pads.index(t) for t in targets]
        assert all(1 <= b - a <= 3 for a, b in zip(kept, kept[1:]))      # at most two left out in a row
        put_on(env, targets[0])
        env.step(act(env))
        assert env.waypoint_index == 1
    assert fewer > 50


# Action sequences found by a scripted search (hill climbing over sequences
# of real actions), one row per decision at the default action_repeat=4 and
# turn bins. Both jump out to the side, pass the wall in the air and land
# back on the path.
NEO_SOLUTIONS = {
    1: [[1, 1, 1, 1, 0, 0, 0, 5, 3], [1, 0, 0, 1, 0, 0, 0, 0, 3], [1, 0, 1, 0, 0, 0, 0, 6, 3], [1, 1, 1, 1, 0, 0, 0, 6, 3],
        [1, 0, 0, 0, 0, 0, 0, 1, 3], [2, 2, 0, 0, 0, 0, 0, 0, 3], [1, 2, 0, 1, 0, 0, 0, 1, 3], [1, 2, 0, 0, 0, 0, 0, 0, 3]],
    2: [[1, 0, 1, 1, 0, 0, 0, 0, 3], [1, 0, 0, 1, 0, 0, 0, 6, 3], [1, 1, 1, 1, 0, 0, 0, 3, 3], [1, 2, 1, 1, 0, 0, 0, 1, 3],
        [1, 2, 0, 0, 0, 0, 0, 2, 3], [1, 2, 0, 1, 0, 0, 0, 4, 3], [1, 2, 0, 0, 0, 0, 0, 1, 3], [1, 2, 0, 0, 0, 0, 0, 5, 3]],
}


def test_chain_neo_layout():
    kinds_seen, lengths_seen = set(), set()
    for name in ("neos", "combo"):
        env = MinecraftEnv(task=name, grid="front", grid_frame="agent")
        for seed in range(150):
            env.reset(seed=seed)
            task = env.task
            kinds_seen.update(task.kinds[1:])
            assert len(task.kinds) == len(task.pads) and len(task.walls) == task.kinds.count("neo")
            if name == "neos":
                assert set(task.kinds[1:]) == {"neo"} and 1 <= len(task.walls) <= 2
            for x0, x1, z0, z1, y in task.walls:
                n = max(x1 - x0, z1 - z0) + 1
                lengths_seen.add(n)
                assert min(x1 - x0, z1 - z0) == 0                  # one block wide
                assert np.all(env.blocks[x0:x1 + 1, y:y + 4, z0:z1 + 1] == STONE)     # path block and 3 of wall
                assert y + 4 >= env.size[1] or np.all(env.blocks[x0:x1 + 1, y + 4, z0:z1 + 1] == AIR)
                # Open on both sides: nothing within two blocks of the wall but
                # the path it stands on (which runs on at both ends)
                box = env.blocks[max(x0 - 2, 0):x1 + 3, y:y + 4, max(z0 - 2, 0):z1 + 3]
                near = (box != AIR) & (box != LAVA)
                assert near.sum() == 4 * n + 4, (seed, near.sum())
            for k, kind in enumerate(task.kinds):
                if kind != "neo":
                    continue
                x0, x1, z0, z1, y = task.pads[k]                   # the landing: 4 free blocks, level with the last platform
                assert sorted((x1 - x0 + 1, z1 - z0 + 1)) == [1, 4] and y == task.pads[k - 1][4]
                assert np.all(env.blocks[x0:x1 + 1, y, z0:z1 + 1] == STONE)
                assert np.all(env.blocks[x0:x1 + 1, y + 1:y + 3, z0:z1 + 1] == AIR)
            gx, gy, gz = env.goal
            assert env.get_block(gx, gy, gz) == DIAMOND and env.get_block(gx, gy - 1, gz) == STONE
    assert kinds_seen == {"jump", "neo"} and lengths_seen == {1, 2}


def test_chain_neo_ends_at_the_diamond():
    """After a last neo the course is not over on landing: the player has to
    go along the landing strip to the diamond at its end."""
    env = MinecraftEnv(task="neos", grid="front", grid_frame="agent")
    for seed in range(30):
        env.reset(seed=seed)
        landing = env.task.pads[-1]
        x0, x1, z0, z1, y = landing
        gx, gy, gz = env.goal
        assert gy == y + 1 and min(abs(gx - x0), abs(gx - x1)) + min(abs(gz - z0), abs(gz - z1)) == 1   # just past the strip
        for far_end in (True, False):                              # the block furthest from the diamond, then the nearest
            cells = [(x, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)]
            x, z = (max if far_end else min)(cells, key=lambda c: abs(c[0] - gx) + abs(c[1] - gz))
            env.pos, env.vel, env.on_ground = [x + 0.5, y + 1.0, z + 0.5], [0.0, RESTING_VY, 0.0], True
            _, reward, terminated, _, info = env.step(act(env))
            if far_end:
                assert not terminated and env.waypoint_index == len(env.waypoints) - 1
                assert env.target() == env.waypoints[-1] == (gx + 0.5, float(gy), gz + 0.5)
            else:
                assert terminated and info["is_success"] and reward > 9


def test_chain_neo_is_possible():
    """The scripted neo solutions also clear a wall built by the chain
    generator: same path, same run-up, so the same jump works."""
    env = MinecraftEnv(task="neos", grid="front", grid_frame="agent")
    done = set()
    for seed in range(400):
        env.reset(seed=seed)
        task = env.task
        x0, x1, z0, z1, y = task.walls[0]
        n = z1 - z0 + 1
        landing = task.pads[1]
        if landing[0] != landing[1] or landing[2] < z0 or n in done:   # want the first neo running toward +Z
            continue
        env.pos = [x0 + 0.5, y + 1.0, z0 - task.RUNWAY + 0.5]      # first block of the run-up, as in NeoTask
        env.yaw, env.vel, env.on_ground = 0.0, [0.0, RESTING_VY, 0.0], True
        for action in NEO_SOLUTIONS[n]:
            _, _, terminated, _, info = env.step(np.array(action))
            if terminated:
                break
        assert not info["dead"] and env.waypoint_index >= 1, (seed, n, env.pos)
        assert env.on_ground and env.pos[2] > z1 + 1               # standing on the path behind the wall
        done.add(n)
    assert done == {1, 2}


def test_mix():
    env = MinecraftEnv(task="mix", grid="front", grid_frame="agent")
    seen = set()
    for seed in range(60):
        env.reset(seed=seed)
        kinds = set(env.task.current.kinds[1:])
        assert kinds in ({"jump"}, {"neo"})                        # an episode is all jumps or all neos
        seen |= kinds
        assert env.task.potential(env) == env.task.current.potential(env)
    assert seen == {"jump", "neo"}
    for _ in range(50):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()


def test_neo_is_possible():
    for neo, actions in NEO_SOLUTIONS.items():
        env, x, z0, wall0 = neo_env(neo)
        off_path = False
        for action in actions:
            assert env.action_space.contains(np.array(action))
            _, reward, terminated, _, info = env.step(np.array(action))
            beside_wall = wall0 - 0.3 < env.pos[2] < wall0 + neo + 0.3
            off_path = off_path or (beside_wall and abs(env.pos[0] - (x + 0.5)) > 0.8)
        assert terminated and info["is_success"] and not info["dead"] and reward > 9, (neo, info)
        assert off_path and env.on_ground and env.pos[2] > wall0 + neo    # went around, standing behind it


def test_diagonal_layout():
    env = chain_env(diag=1.0)
    for seed in range(40):
        env.reset(seed=seed)
        pads = env.task.pads
        for a, b in zip(pads, pads[1:]):
            jump = jump_between(a, b, env.task.max_gap)
            assert jump and jump["overlap"] == 0 and jump["reach"] <= env.task.max_gap[jump["rise"]] + CORNER
    # With stacks: each is two blocks on a block level with its take-off platform, touching it
    # on the side the landing is on, and nowhere near anything else
    env = chain_env(diag=1.0, stack=1.0)
    seen = 0
    for seed in range(40):
        env.reset(seed=seed)
        pads = env.task.pads
        for (x, y, z), k in env.task.stacks:
            a, b = pads[k - 1], pads[k]
            jump = jump_between(a, b, env.task.max_gap)
            assert jump["gap"] > jump["side"] >= 1 and y == a[4]
            assert np.all(env.blocks[x, y:y + 3, z] == STONE) and (y + 3 >= env.size[1] or env.blocks[x, y + 3, z] == AIR)
            beside_x, beside_z = a[0] - 1 <= x <= a[1] + 1, a[2] - 1 <= z <= a[3] + 1
            assert beside_x and beside_z and not (a[0] <= x <= a[1] and a[2] <= z <= a[3])
            assert min(abs(x - b[0]), abs(x - b[1])) <= jump["gap"] + 1 and min(abs(z - b[2]), abs(z - b[3])) <= jump["gap"] + 1
            for j, other in enumerate(pads):
                if j not in (k - 1, k):
                    assert not (other[0] - 1 <= x <= other[1] + 1 and other[2] - 1 <= z <= other[3] + 1)
            seen += 1
    assert seen > 20
    env = chain_env()                                        # without it, every jump is a straight one as before
    for seed in range(40):
        env.reset(seed=seed)
        pads = env.task.pads
        assert all(jump_between(a, b, env.task.max_gap)["overlap"] >= 1 for a, b in zip(pads, pads[1:]))


def test_diagonal_jumps_are_possible():
    # Every diagonal jump the courses may ask for, from a 1x1 onto a 1x1: sprint at the landing
    # from the far corner, jump after a few ticks, hold the keys, sneak on landing. Several
    # run-up lengths in a row have to work, so that a decision every 2 ticks is fine enough.
    env = chain_env()
    env.reset(seed=0)
    X, _, Z = env.size
    max_gap = env.task.max_gap

    def lands(gap, side, rise, start_in, run, stack=False, aim=(0.0, 0.0)):
        env.blocks[:] = AIR
        env.fill(0, X, 0, 1, 0, Z, LAVA)
        bx, by, bz = 8 + 1 + gap, 2 + rise, 8 + 1 + side
        env.blocks[8, 2, 8] = env.blocks[bx, by, bz] = STONE
        if stack:                                            # beside the take-off, on the landing's side
            env.fill(8, 9, 2, 3 + env.task.STACK_HEIGHT, 9, 10, STONE)
        x = z = 8 + start_in
        env.set_player_state({"pos": [x, 3.0, z], "vel": [0.0, RESTING_VY, 0.0], "pitch": 0.0,
                              "yaw": math.degrees(math.atan2(-(bx + 0.5 + aim[0] - x), bz + 0.5 + aim[1] - z)),
                              "on_ground": True, "sprinting": False, "sneaking": False, "height": 1.8,
                              "fall_distance": 0.0, "hit_wall": False, "jump_delay": 0})
        for t in range(run + 60):
            if env.dead:
                return False
            if t > run and env.on_ground:
                env._tick(0.0, 0.0, 0, 0, False, False, True, False, False)       # landed: sneak
            else:
                env._tick(0.0, 0.0, 1, 0, t == run, True, False, False, False)
        return (env.on_ground and abs(env.pos[1] - (by + 1)) < 1e-3
                and bx - 0.3 < env.pos[0] < bx + 1.3 and bz - 0.3 < env.pos[2] < bz + 1.3)

    checked = stacked = 0
    for rise in (-1, 0, 1):
        for gap in range(1, 4):
            for side in range(gap + 1):
                jump = jump_between((8, 8, 8, 8, 2), (9 + gap, 9 + gap, 9 + side, 9 + side, 2 + rise), max_gap)
                assert (jump is not None) == (math.hypot(gap, side) <= max_gap[rise] + CORNER)
                if jump is None:
                    continue
                runs = {run for run in range(14) for start_in in (-0.25, 0.0, 0.25) if lands(gap, side, rise, start_in, run)}
                assert any({run, run + 1, run + 2} <= runs for run in runs), (rise, gap, side, sorted(runs))
                checked += 1
                if gap > side >= 1:                          # the ones that may get a stack: still possible with it
                    runs = {run for run in range(14) for start_in in (-0.25, 0.0, 0.25)
                            for aim in ((0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3))
                            if lands(gap, side, rise, start_in, run, stack=True, aim=aim)}
                    assert any({run, run + 1, run + 2} <= runs for run in runs), ("stack", rise, gap, side, sorted(runs))
                    stacked += 1
    assert checked == 18 and stacked == 5                    # 4 going up, 7 level, 7 going down


def test_diagonal_neo():
    env = MinecraftEnv(task="dneos", action_repeat=1, grid="front", grid_frame="agent")
    seen = passed = 0
    for seed in range(30):
        env.reset(seed=seed)
        task = env.task
        for k, steps, m in task.stairs:
            assert task.kinds[k] == "dneo" and task.pads[k] in steps
            (sx, sy, sz), = [cell for cell, link in task.stacks if link == k]
            x0, x1, z0, z1, y = steps[m]
            assert x0 <= sx <= x1 and z0 <= sz <= z1 and sy == y          # the stack is on one block of step m
            assert np.all(env.blocks[sx, y:y + 3, sz] == STONE)
            for i, (a0, a1, b0, b1, by) in enumerate(steps):              # two blocks of stone each, open above
                assert (a1 - a0 + 1) * (b1 - b0 + 1) == 2 and by == y
                assert np.all(env.blocks[a0:a1 + 1, y, b0:b1 + 1] == STONE)
                if i != m and (i < len(steps) - 1 or k < len(task.pads) - 1):
                    assert np.all(env.blocks[a0:a1 + 1, y + 1:y + 3, b0:b1 + 1] == AIR)
            # Each step is one block along and one to the side of the one before
            mids = [((a0 + a1 + 1) / 2, (b0 + b1 + 1) / 2) for a0, a1, b0, b1, _ in steps]
            hx, hz = mids[1][0] - mids[0][0], mids[1][1] - mids[0][1]
            assert abs(hx) == abs(hz) == 1.0 and all(
                (c[0] - b[0], c[1] - b[1]) == (hx, hz) for b, c in zip(mids, mids[1:]))
            # It can be passed: from the step before the stack, walk up the diagonal and jump once
            yaw = math.degrees(math.atan2(-hx, hz))
            a0, a1, b0, b1, _ = steps[m - 1]
            blocks = env.blocks.copy()

            def gets_past(x, z, run):
                env.blocks[:] = blocks
                env.set_player_state({"pos": [x, y + 1.0, z], "vel": [0.0, RESTING_VY, 0.0], "yaw": yaw, "pitch": 0.0,
                                      "on_ground": True, "sprinting": False, "sneaking": False, "height": 1.8,
                                      "fall_distance": 0.0, "hit_wall": False, "jump_delay": 0})
                for t in range(60):
                    if env.dead:
                        return False
                    if t <= run or not env.on_ground:
                        env._tick(0.0, 0.0, 1, 0, t == run, False, False, False, False)
                    else:
                        env._tick(0.0, 0.0, 0, 0, False, False, True, False, False)
                return any(task._standing_on(env, later) for later in steps[m + 1:])

            starts = [(a0 + 0.5 + i, b0 + 0.5 + j) for i in range(a1 - a0 + 1) for j in range(b1 - b0 + 1)]
            passed += any(gets_past(x, z, run) for x, z in starts for run in range(16))
            seen += 1
            env.reset(seed=seed)
    assert seen > 25 and passed == seen
    env = chain_env()                                        # off by default
    env.reset(seed=0)
    assert env.task.stairs == [] and "dneo" not in env.task.kinds


def fewest_moves(task, at):
    """A router for the tests: the route with the fewest moves."""
    back, queue = {at: None}, [at]
    for a in queue:
        for b in task.edges[a]:
            if b not in back:
                back[b] = a
                queue.append(b)
    if task.goal_node not in back:
        return None
    route = [task.goal_node]
    while back[route[-1]] is not None:
        route.append(back[route[-1]])
    return route[::-1]


def test_sprawl_layout():
    env = MinecraftEnv(task="sprawl", grid="front", grid_frame="agent")
    choices = neos = 0
    for seed in range(150):
        env.reset(seed=seed)
        task = env.task
        nodes, edges = task.nodes, task.edges
        # the spine is a route of real moves from the start pad to the pad with the diamond
        assert task.spine[0] == 0 and task.spine[-1] == task.goal_node and task.route == task.spine
        assert all(b in edges[a] for a, b in zip(task.spine, task.spine[1:]))
        assert all(kind == "neo" or what["overlap"] >= 1                 # and none of them is a diagonal
                   for kind, what in (edges[a][b] for a, b in zip(task.spine, task.spine[1:])))
        gx, gy, gz = env.goal
        x0, x1, z0, z1, y = nodes[task.goal_node]
        assert (x1 - x0, z1 - z0) == (2, 2) and (gx, gy, gz) == (x0 + 1, y + 1, z0 + 1) and env.blocks[gx, gy, gz] == DIAMOND
        # platforms are stone with air above, apart from each other; every jump on offer is a straight one
        for i, (x0, x1, z0, z1, y) in enumerate(nodes):
            assert np.all(env.blocks[x0:x1 + 1, y, z0:z1 + 1] == STONE)
            assert i == task.goal_node or np.all(env.blocks[x0:x1 + 1, y + 1:y + 3, z0:z1 + 1] == AIR)
            for b, (kind, what) in edges[i].items():
                if kind == "jump":
                    assert 1 <= what["gap"] <= 3 and abs(what["rise"]) <= 1
                    assert what["overlap"] == 0 or (what["side"] == 0 and what["reach"] == what["gap"])
                else:
                    parent, wall, path = task.neo_of[b]
                    assert parent == i and what == max(wall[1] - wall[0], wall[3] - wall[2]) + 1
                    assert np.all(env.blocks[wall[0]:wall[1] + 1, wall[4] + 1:wall[4] + 4, wall[2]:wall[3] + 1] == STONE)
        # the waypoints follow the route: one per platform after the first, then the diamond
        assert len(env.waypoints) == len(task.route) and len(task.kinds) == len(task.route)
        assert task.kinds.count("neo") == len(task.walls)
        neos += "neo" in task.kinds
        choices += fewest_moves(task, 0) != task.spine or len(edges[0]) > 1
        _, _, terminated, _, _ = env.step(act(env))
        assert not terminated
    assert 50 < neos < 120 and choices > 20                  # a mix: with and without walls, with and without a choice


def test_scatter_layout():
    env = MinecraftEnv(task="scatter", grid="front", grid_frame="agent", action_repeat=1)
    neos, ways = 0, set()
    for seed in range(150):
        env.reset(seed=seed)
        task = env.task
        nodes, edges = task.nodes, task.edges
        assert task.spine[0] == 0 and task.spine[-1] == task.goal_node and task.route == task.spine
        assert all(b in edges[a] for a, b in zip(task.spine, task.spine[1:]))
        gx, gy, gz = env.goal
        x0, x1, z0, z1, y = nodes[task.goal_node]
        assert (x1 - x0, z1 - z0) == (2, 2) and (gx, gy, gz) == (x0 + 1, y + 1, z0 + 1) and env.blocks[gx, gy, gz] == DIAMOND
        assert math.hypot(gx - env.pos[0], gz - env.pos[2]) > 10
        # two ways to the diamond with no platform in common, and neither is short
        first = fewest_moves(task, 0)
        assert len(first) - 1 >= 4
        kept, task.edges = task.edges, {a: {b: e for b, e in out.items() if b not in first[1:-1]} for a, out in edges.items()}
        assert fewest_moves(task, 0)
        task.edges = kept
        # platforms are stone with air above and apart from each other
        for i, (x0, x1, z0, z1, y) in enumerate(nodes):
            assert np.all(env.blocks[x0:x1 + 1, y, z0:z1 + 1] == STONE)
            assert i == task.goal_node or np.all(env.blocks[x0:x1 + 1, y + 1:y + 3, z0:z1 + 1] == AIR)
            for j in range(i):
                a, joined = nodes[j], task.neo_of.get(i, (None,))[0] == j or task.neo_of.get(j, (None,))[0] == i
                assert joined or not (a[0] <= x1 + 1 and x0 <= a[1] + 1 and a[2] <= z1 + 1 and z0 <= a[3] + 1)
        # a neo: a path from its platform to its landing, with the wall on it, running the way the task says
        for landing, (parent, wall, path) in task.neo_of.items():
            way = task.neo_way[landing]
            assert edges[parent][landing] == ("neo", max(wall[1] - wall[0], wall[3] - wall[2]) + 1)
            assert task.heading(parent, landing) == way
            assert np.all(env.blocks[path[0]:path[1] + 1, path[4], path[2]:path[3] + 1] == STONE)
            assert np.all(env.blocks[wall[0]:wall[1] + 1, wall[4] + 1:wall[4] + 4, wall[2]:wall[3] + 1] == STONE)
            (px, pz), (lx, lz) = [((b[0] + b[1]) / 2, (b[2] + b[3]) / 2) for b in (nodes[parent], nodes[landing])]
            assert (lx - px) * way[0] + (lz - pz) * way[1] > 4
            # standing on the path before the wall is standing on the platform it runs from
            x = wall[0] - 1 if way[0] > 0 else wall[1] + 1 if way[0] < 0 else wall[0]
            z = wall[2] - 1 if way[1] > 0 else wall[3] + 1 if way[1] < 0 else wall[2]
            put_on(env, (x, x, z, z, wall[4]))
            assert task.node_under(env) == parent
            put_on(env, nodes[landing])
            assert task.node_under(env) == landing
            assert min(wall[0], wall[2], 31 - wall[1], 31 - wall[3]) >= 4       # clear of the edge of the world
            ways.add(way)
            neos += 1
        assert len(env.waypoints) == len(task.route) and task.kinds.count("neo") == len(task.walls) == len(task.ways)
    assert neos > 50 and len(ways) == 4                      # neos, and running all four ways


def test_start_anywhere():
    # Some episodes start on a platform other than the start pad, on a route from there to the diamond
    env = MinecraftEnv(task="scatterf", grid="front", grid_frame="agent", action_repeat=1)
    elsewhere = 0
    for seed in range(80):
        env.reset(seed=seed)
        task = env.task
        start = task.route[0]
        assert task.at == start and task.came is None and task.node_under(env) == start
        assert task.route[-1] == task.goal_node and start != task.goal_node
        assert all(b in task.edges[a] for a, b in zip(task.route, task.route[1:]))
        assert len(env.waypoints) == len(task.route)
        elsewhere += start != 0
        _, _, terminated, _, _ = env.step(act(env))
        assert not terminated
    assert 20 < elsewhere < 60
    env = MinecraftEnv(task="scatter", grid="front", grid_frame="agent", task_kwargs={"start_anywhere": 1.0})
    for seed in range(20):                                   # with no router: the shortest way from there
        env.reset(seed=seed)
        assert env.task.route == fewest_moves(env.task, env.task.route[0]) and env.task.route[0] != 0


def test_sprawl_router():
    # The router chooses the route, and is asked again when the player lands off it
    env = MinecraftEnv(task="sprawl", grid="front", grid_frame="agent", action_repeat=1, task_kwargs={"router": fewest_moves})
    replanned = 0
    for seed in range(60):
        env.reset(seed=seed)
        task = env.task
        assert task.route == fewest_moves(task, 0) and len(task.route) <= len(task.spine)
        off = [i for i in range(1, len(task.nodes)) if i not in task.route and fewest_moves(task, i)]
        if not off:
            continue
        put_on(env, task.nodes[off[0]])
        env.step(act(env))
        assert task.route == fewest_moves(task, off[0]) and task.route[0] == off[0] and env.waypoint_index == 0
        assert len(env.waypoints) == len(task.route)
        replanned += 1
        put_on(env, task.nodes[task.route[1]], corner=True)  # on to the next platform of the new route: no new plan
        route = task.route
        env.step(act(env))
        assert task.route is route and env.waypoint_index == 1
    assert replanned > 20


def test_sprawl_off_route():
    # Landing where it was not sent costs off_route, once; landing where it was sent costs nothing
    env = MinecraftEnv(task="sprawlr", grid="front", grid_frame="agent", action_repeat=1, shaping="none")
    assert env.task.off_route == 1.0
    routes, strayed, skipped = set(), 0, 0
    for seed in range(60):
        _, info = env.reset(seed=seed)
        task = env.task
        route = list(task.route)
        routes.add(tuple(route))
        assert route[0] == 0 and route[-1] == task.goal_node and info["strays"] == 0
        assert all(b in task.edges[a] for a, b in zip(route, route[1:]))
        put_on(env, task.nodes[route[1]])
        _, reward, _, _, info = env.step(act(env))
        assert abs(reward + env.step_penalty) < 1e-9 and info["strays"] == 0 and task.route == route
        off = [i for i in range(1, len(task.nodes)) if i not in route and fewest_moves(task, i)]
        if off:
            put_on(env, task.nodes[off[0]])
            _, reward, _, _, info = env.step(act(env))
            assert abs(reward + env.step_penalty + 1.0) < 1e-9 and info["strays"] == 1
            assert task.route[0] == off[0]                   # and a new route from there
            _, reward, _, _, info = env.step(act(env))
            assert abs(reward + env.step_penalty) < 1e-9 and info["strays"] == 1
            strayed += 1
        elif len(route) > 4:                                 # two platforms further along its own route: the same cost
            put_on(env, task.nodes[route[3]], corner=True)
            _, reward, _, _, info = env.step(act(env))
            assert abs(reward + env.step_penalty + 1.0) < 1e-9 and info["strays"] == 1
            assert task.route == route and env.waypoint_index == 3
            skipped += 1
    assert strayed > 20 and skipped > 0 and len(routes) > 50
    env.reset(seed=3)
    again = list(env.task.route)
    env.reset(seed=3)
    assert env.task.route == again                           # the routes are drawn from the episode's seed


def test_planner():
    import planner
    # The success model finds the chances behind the attempts it is shown
    rng = np.random.default_rng(0)
    easy, hard = np.zeros(len(planner.NAMES)), np.zeros(len(planner.NAMES))
    easy[planner.NAMES.index("jump +0, gap 1")] = 1
    hard[planner.NAMES.index("neo, wall 2")] = 1
    made = np.concatenate([rng.random(400) < 0.9, rng.random(400) < 0.3])
    model = planner.SuccessModel.fit([easy] * 400 + [hard] * 400, made)
    assert abs(model.chance(easy) - 0.9) < 0.04 and abs(model.chance(hard) - 0.3) < 0.06
    # Routes are real ones; none has fewer moves than fewest(), none the model likes better than safest()
    env = MinecraftEnv(task="sprawl", grid="front", grid_frame="agent")
    differ = 0
    for seed in range(100):
        env.reset(seed=seed)
        task = env.task
        short, safe = planner.fewest(task, 0), planner.safest(model)(task, 0)
        for route in (short, safe):
            assert route[0] == 0 and route[-1] == task.goal_node
            assert all(b in task.edges[a] for a, b in zip(route, route[1:]))
        assert len(short) <= min(len(task.spine), len(safe))
        chances = [planner.route_chance(model, task, route) for route in (safe, short, task.spine)]
        assert chances[0] >= max(chances) - 1e-9
        differ += safe != short
        assert planner.once(planner.fewest)(task, 0) == short and planner.once(planner.fewest)(task, 1) is None
    assert differ > 5


def test_blockplan_read():
    import blockplan
    # A hand-made world: a 3x3 pad with a path running on from it, a wall on the path, and a 1x1 two blocks off the pad
    blocks = np.zeros((16, 8, 16), dtype=np.int8)
    blocks[:, 0, :] = LAVA
    blocks[2:5, 2, 2:5] = STONE                              # the pad
    blocks[5:12, 2, 3] = STONE                               # the path: x 5..11 at z 3
    blocks[8:10, 3:6, 3] = STONE                             # a wall 2 long on it
    blocks[3, 3, 7] = STONE                                  # the 1x1, a block higher, 2 of air from the pad
    blocks[13, 2, 12] = STONE                                # too far from everything
    surfaces, edges = blockplan.read(blocks)
    cells = lambda boxes: {(x, z, b[4]) for b in boxes for x in range(b[0], b[1] + 1) for z in range(b[2], b[3] + 1)}
    found = {frozenset(cells(boxes)): i for i, boxes in enumerate(surfaces)}
    pad = found[frozenset({(x, z, 2) for x in range(2, 5) for z in range(2, 5)} | {(x, 3, 2) for x in range(5, 8)})]
    landing = found[frozenset({(10, 3, 2), (11, 3, 2)})]
    single = found[frozenset({(3, 7, 3)})]
    alone = found[frozenset({(13, 12, 2)})]
    wall_top = found[frozenset({(8, 3, 5), (9, 3, 5)})]
    assert len(surfaces) == 5
    assert surfaces[pad][0] == (2, 4, 2, 4, 2)               # the biggest box of the pad's surface is the pad
    assert edges[pad][landing] == ("move", {"reach": 2.0, "rise": 0})      # the neo: 2 blocks, with the wall in them
    assert edges[landing][pad][1]["reach"] == 2.0
    assert edges[pad][single] == ("move", {"reach": 2.0, "rise": 1}) and edges[single][pad][1]["rise"] == -1
    assert not edges[alone] and not edges[wall_top] and wall_top not in edges[pad]     # 3 up is not a move
    # the diamond is not ground, and neither is the block under it
    blocks[3, 3, 3] = DIAMOND
    surfaces, _ = blockplan.read(blocks)
    assert not any((3, 3) in {(x, z) for b in boxes for x in range(b[0], b[1] + 1) for z in range(b[2], b[3] + 1)}
                   for boxes in surfaces if boxes[0][4] in (2, 3) and boxes[0][:4] != (3, 3, 7, 7))

    # On scatter courses: every platform of the generator is inside one surface, and every move of
    # the generator is a candidate. The task then runs on what was read.
    plain = MinecraftEnv(task="scatter", grid="front", grid_frame="agent")
    env = MinecraftEnv(task="scatter", grid="front", grid_frame="agent", action_repeat=1,
                       task_kwargs={"from_blocks": True, "router": fewest_moves})
    more = 0
    for seed in range(40):
        plain.reset(seed=seed)
        env.reset(seed=seed)
        task, gen = env.task, plain.task
        assert np.array_equal(env.blocks, plain.blocks)
        def holding(box):
            return next(i for i, boxes in enumerate(task.areas)
                        if any(b[4] == box[4] and b[0] <= box[0] <= b[1] and b[2] <= box[2] <= b[3] for b in boxes))
        at = [holding(box) for box in gen.nodes]
        assert at[0] == 0 and at[gen.goal_node] == task.goal_node and task.node_under(env) == 0
        assert all(at[a] == at[b] or at[b] in task.edges[at[a]] for a in gen.edges for b in gen.edges[a])
        more += sum(len(out) for out in task.edges.values()) > sum(len(out) for out in gen.edges.values())
        assert task.route == fewest_moves(task, 0) and len(env.waypoints) == len(task.route)
        put_on(env, task.nodes[task.route[1]])
        env.step(act(env))
        assert env.waypoint_index == 1 and task.at == task.route[1]
    assert more > 30                                         # and more moves are on offer than the generator's


def test_blockplan_view():
    import blockplan
    env = MinecraftEnv(task="scatter", grid="front", grid_frame="agent")
    size = len(blockplan.AHEAD) * len(blockplan.SIDE)
    for seed in range(20):
        env.reset(seed=seed)
        task = env.task
        top = blockplan.top_of(env.blocks)
        for a, b in zip(task.spine, task.spine[1:]):
            row = blockplan.describe(task, a, b, (1, 0))
            assert row.shape == (size + blockplan.EXTRAS,) and np.all(np.abs(row[:size]) <= 1)
            grid = row[:size].reshape(len(blockplan.AHEAD), len(blockplan.SIDE))
            assert grid[2, 6] == 0.0                         # the block stood on is level with itself
            # the same move in a world with x and z swapped looks the same, mirrored
            flipped = blockplan.top_of(env.blocks.transpose(2, 1, 0))
            x0, x1, z0, z1, y = task.nodes[b]
            dst = ((x0 + x1 + 1) / 2, y + 1.0, (z0 + z1 + 1) / 2)
            src = min(((min(max(math.floor(dst[0]), q[0]), q[1]) + 0.5, q[4] + 1.0, min(max(math.floor(dst[2]), q[2]), q[3]) + 0.5)
                       for q in task.areas[a]), key=lambda c: math.hypot(c[0] - dst[0], c[2] - dst[2]))
            assert np.allclose(row, blockplan.view(top, src, dst, (1, 0)))
            other = blockplan.view(flipped, src[::-1], dst[::-1], (0, 1))
            assert np.allclose(blockplan.mirrored([row])[0], other)
            assert np.allclose(blockplan.mirrored(blockplan.mirrored([row]))[0], row)
    standing = blockplan.view(top, src, dst, None)
    assert tuple(standing[-3:]) == (0.0, 0.0, 0.0) and tuple(row[-3:]) != (0.0, 0.0, 0.0)


def test_block_model():
    import tempfile

    import blockplan
    import planner
    # Moves that are made exactly when nothing stands 3 blocks ahead: learned from the picture alone
    rng = np.random.default_rng(0)
    size = len(blockplan.AHEAD) * len(blockplan.SIDE)
    rows = rng.choice([-1.0, 0.0], size=(1200, size + blockplan.EXTRAS))
    wall = rng.random(1200) < 0.5
    rows[:, 5 * len(blockplan.SIDE) + 6] = np.where(wall, 1.0, -1.0)
    made = (~wall).astype(float)
    model, loss = blockplan.BlockModel.fit(rows[:800], made[:800], rows[800:1000], made[800:1000], epochs=40)
    chance = model.chance(rows[1000:])
    assert loss < 0.1 and np.all((chance > 0.5) == (made[1000:] > 0.5)) and model.attempts == 800
    assert 0.0 < float(model.chance(rows[0])) < 1.0
    with tempfile.TemporaryDirectory() as folder:
        model.save(f"{folder}/m.npz")
        again = blockplan.BlockModel.load(f"{folder}/m.npz")
    assert np.allclose(again.chance(rows[1000:]), chance) and again.attempts == 800
    # and it plugs into the route search
    env = MinecraftEnv(task="scatter", grid="front", grid_frame="agent", task_kwargs={"from_blocks": True})
    env.reset(seed=0)
    route = planner.safest(model, blockplan.describe)(env.task, 0)
    assert route[0] == 0 and route[-1] == env.task.goal_node
    assert 0.0 <= planner.route_chance(model, env.task, route, describe=blockplan.describe) <= 1.0


def test_lava_hidden_and_channel():
    # Hidden, a course looks the same at every height: no cell of the grid reads below zero
    n = 7 * 6 * 11
    for lava in ("shown", "hidden"):
        env = MinecraftEnv(task="chain", grid="front", grid_frame="agent", lava=lava)
        low = 0
        for seed in range(30):
            obs, _ = env.reset(seed=seed)
            low += (obs[-n:] < 0).any()
        assert (low > 0) == (lava == "shown")
    env.set_block(1, 1, 1, LAVA)                             # and a block placed later is drawn the same way
    assert (env._obs_world >= 0).all()
    # In a channel: the hidden observation, then a grid that is 1 exactly where the shown one is -1
    shown, hidden, channel = (MinecraftEnv(task="chain", grid="front", grid_frame="agent", lava=lava)
                              for lava in ("shown", "hidden", "channel"))
    assert channel.observation_space.shape == (HEAD_SIZE + 2 * n,)
    seen = 0
    for seed in range(30):
        a, b, c = (env.reset(seed=seed)[0] for env in (shown, hidden, channel))
        for _ in range(10):
            assert np.array_equal(c[:-n], b) and np.array_equal(c[-n:], (a[-n:] < 0).astype(np.float32))
            seen += c[-n:].sum()
            action = shown.action_space.sample()
            a, b, c = (env.step(action)[0] for env in (shown, hidden, channel))
    assert seen > 0


def test_neo_shapes():
    # run-up, landing and waypoint drawn per neo; the default courses are untouched by the new options
    task = ChainTask(jumps=1, neo=1.0, neo_len=(1, 2, 3), neo_run=(1, 2, 3, 4), neo_land=(1, 2, 3, 4), neo_spot="any")
    env = MinecraftEnv(task=task)
    seen = set()
    for seed in range(300):
        env.reset(seed=seed)
        (px0, px1, pz0, pz1, y), (wx0, wx1, wz0, wz1, _), (lx0, lx1, lz0, lz1, _) = task.pads[0], task.walls[0], task.pads[1]
        dx, dz = task.ways[0]
        run = (wx0 - px1 - 1 if dx > 0 else px0 - wx1 - 1) if dx else (wz0 - pz1 - 1 if dz > 0 else pz0 - wz1 - 1)
        land = max(lx1 - lx0, lz1 - lz0) + 1
        seen.add((run, land))
        wx, wy, wz = env.waypoints[0]
        assert wx % 1 == 0.5 and wz % 1 == 0.5 and lx0 <= wx <= lx1 + 1 and lz0 <= wz <= lz1 + 1 and wy == y + 1
        assert env.get_block(*env.goal) == DIAMOND
    assert seen == {(r, l) for r in (1, 2, 3, 4) for l in (1, 2, 3, 4)}, seen
    a, b = MinecraftEnv(task="neo3only"), MinecraftEnv(task=ChainTask(jumps=1, neo=1.0, neo_len=(3,), wall_margin=6, neo_run=(4,), neo_land=(4,)))
    for seed in range(20):
        assert np.array_equal(a.reset(seed=seed)[0], b.reset(seed=seed)[0])


def _ground(heights, default=3, size=(12, 12, 12)):
    """A world from column heights: {(x, z): height of the top block}, the rest at `default`."""
    blocks = np.zeros(size, dtype=np.int8)
    for x in range(size[0]):
        for z in range(size[2]):
            blocks[x, :heights.get((x, z), default) + 1, z] = STONE
    return Ground(blocks)


def _moves(ground, a, b=None):
    """Kinds of the moves out of cell a (to cell b, if given)."""
    i, wanted = ground.at(*a), None if b is None else ground.at(*b)
    return sorted(KINDS[kind] for j, moves in enumerate(ground.into) for src, _, kind in moves
                  if src == i and (b is None or j == wanted))


def test_pathfind_moves():
    # open ground: only walking, in all 8 directions, and no jump is looked for
    flat = _ground({})
    assert _moves(flat, (5, 4, 5)) == ["walk"] * 8
    # a block up, a block down, 3 down, 4 down (no move), a 2-block face (no move)
    g = _ground({(6, 5): 4, (4, 5): 2, (5, 6): 0, (5, 4): 5})
    assert _moves(g, (5, 4, 5), (6, 5, 5)) == ["step"] and _moves(g, (5, 4, 5), (4, 3, 5)) == ["drop"]
    assert _moves(g, (5, 4, 5), (5, 1, 6)) == ["drop"] and _moves(g, (5, 4, 5), (5, 6, 4)) == []
    assert all(cost < 3 for moves in g.into for _, cost, kind in moves if KINDS[kind] == "drop")
    assert _moves(_ground({(5, 6): -1}), (5, 4, 5), (5, 0, 6)) == []
    # no stepping up under a ceiling two blocks above the feet
    low = _ground({(6, 5): 4})
    assert _moves(low, (5, 4, 5), (6, 5, 5)) == ["step"]
    blocks = np.zeros((12, 12, 12), dtype=np.int8)
    blocks[:, :4] = STONE
    blocks[6, 4, 5] = STONE
    blocks[5, 6, 5] = STONE
    assert _moves(Ground(blocks), (5, 4, 5), (6, 5, 5)) == []

    # A mountainside, as in the game: a ledge with the mountain on one side and a drop on the other.
    # Along the ledge (the "diamond pair"): a walk.
    side = {(x, z): 9 for x in range(12) for z in range(5)} | {(x, z): 0 for x in range(12) for z in range(6, 12)}
    assert _moves(_ground(side), (5, 4, 5), (6, 4, 5)) == ["walk"]
    # A column of the mountain sticks out across the ledge (the "gold pair"): past it through the open air
    assert _moves(_ground(side | {(6, 5): 9}), (5, 4, 5), (7, 4, 5)) == ["neo 1"]
    assert _moves(_ground(side | {(6, 5): 9, (7, 5): 9}), (5, 4, 5), (8, 4, 5)) == ["neo 2"]
    # The ledge carries on a block out and a block up, the mountain filling the corner between (the "emerald pair")
    up = _ground(side | {(6, 5): 9, (6, 6): 4})
    assert _moves(up, (5, 4, 5), (6, 5, 6)) == ["corner"] and _moves(up, (6, 5, 6), (5, 4, 5)) == ["corner"]
    # the same on one level, and with the open corner standable: then it is two walks, not a hop
    assert _moves(_ground(side | {(6, 5): 9, (6, 6): 3}), (5, 4, 5), (6, 4, 6)) == ["corner"]
    assert _moves(_ground(side | {(6, 5): 9, (6, 6): 3, (5, 6): 3}), (5, 4, 5), (6, 4, 6)) == []
    # two along and one out, the straight line walled off
    assert _moves(_ground(side | {(6, 5): 9, (7, 6): 3}), (5, 4, 5), (7, 4, 6)) == ["around"]
    # Up a cliffside: the next ledge is a block higher, past a notch in the mountain
    assert _moves(_ground(side | {(6, 5): 0, (7, 5): 4}), (5, 4, 5), (7, 5, 5)) == ["jump 1"]
    assert _moves(_ground(side | {(6, 5): 0, (7, 6): 4}), (5, 4, 5), (7, 5, 6)) == ["jump 1"]
    # no jump lands 3 lower (with the jump's own rise that is a fall of over 4), but one lands 2 lower
    assert _moves(_ground(side | {(6, 5): 0, (7, 5): 0}), (5, 4, 5), (7, 1, 5)) == []
    assert _moves(_ground(side | {(6, 5): 0, (7, 5): 1}), (5, 4, 5), (7, 2, 5)) == ["jump 1"]
    # a gap of 2 in open ground is jumped, a gap of 4 is not
    gap = {(x, z): 0 for x in (5, 6) for z in range(12)}
    assert _moves(_ground(gap), (4, 4, 5), (7, 4, 5)) == ["jump 2"]
    wide = _ground(gap | {(x, z): 0 for x in (7, 8) for z in range(12)})
    assert _moves(wide, (4, 4, 5), (9, 4, 5)) == [] and _moves(wide, (4, 4, 5), (5, 1, 5)) == ["drop"]


def test_pathfind_routes():
    # A face 2 blocks high across the world, with one staircase in it: the route goes round by the stairs
    heights = {(x, z): 5 for x in range(8, 16) for z in range(16)} | {(7, 12): 4}
    ground = _ground(heights, size=(16, 12, 16))
    routes = ground.to(12, 6, 3)
    start = ground.at(3, 4, 3)
    cells, kinds = routes.route(start)
    assert set(kinds) == {"walk", "step"} and kinds.count("step") == 2
    assert ground.xyz[cells[kinds.index("step") + 1]] == (7, 5, 12)
    # waypoints: a few, none further than SIGHT from the one before, the last one the goal
    points = [ground.xyz[i] for i in routes.target(start)]
    assert points[-1] == (12, 6, 3) and 3 <= len(points) <= 12
    for a, b in zip([(3, 4, 3)] + points, points):
        assert math.hypot(b[0] - a[0], b[2] - a[2]) <= SIGHT
    # the waypoints are fixed in the world: further along the route, the same ones are left
    assert [ground.xyz[i] for i in routes.target(cells[4])] == points[-len(routes.target(cells[4])):]
    # every cell has a route: down the face is a drop of 2
    assert np.isfinite(routes.cost).all()
    # a pit 5 deep has no way out
    pit = _ground({(5, 5): 0}, default=5)
    assert pit.to(2, 6, 2).cost[pit.at(5, 1, 5)] == math.inf


def test_plan():
    # the game's side: a box of blocks around the player, and a goal that may be outside it
    blocks = np.zeros((17, 8, 17), dtype=np.int8)
    blocks[:, :3] = STONE                                   # ground with its top at y = 2: feet at 3
    blocks[10, 3:6, :14] = STONE                            # a wall 3 high across most of the box
    # goal inside the box, behind the wall: round its end, and the last waypoint is the goal
    points, arrives = plan(blocks, (3.5, 3.0, 3.5), (14.5, 3.0, 3.5))
    assert arrives and points[-1] == (14.5, 3.0, 3.5) and any(z > 14 for _, _, z in points)
    # goal far outside: to the cell of the box nearest it, and not "there"
    points, arrives = plan(blocks, (3.5, 3.0, 3.5), (60.5, 3.0, 3.5))
    assert not arrives and points[-1] == (16.5, 3.0, 3.5)
    # in mid-air there is no plan; standing over an edge counts as standing on the block
    assert plan(blocks, (3.5, 3.4, 3.5), (14.5, 3.0, 3.5)) == ([], False)
    blocks[4:, :3, :] = AIR
    blocks[4:, 0, :] = STONE
    points, _ = plan(blocks, (4.2, 3.0, 3.5), (3.5, 3.0, 9.5))
    assert points[-1] == (3.5, 3.0, 9.5)


def test_explorer():
    # flat ground with a dead end on the straight line to the goal: a pocket of walls, open towards the player
    world = np.zeros((48, 12, 24), dtype=np.int8)
    world[:, :3] = STONE                                    # feet at 3
    world[20, 3:6, 4:21] = STONE                            # the back of the pocket
    world[14:21, 3:6, 4] = STONE                            # and its two sides; the ways round are at z < 4 and z > 20
    world[14:21, 3:6, 20] = STONE
    shift = (-100, 60, 200)                                 # the game's coordinates are not the array's

    def box(x, z):
        """The 17 x 12 x 17 blocks around a player, wall beyond the world, and where its corner is in the game."""
        out = np.full((17, 12, 17), STONE, dtype=np.int8)
        xs, zs = np.arange(x - 8, x + 9), np.arange(z - 8, z + 9)
        ok = ((xs >= 0) & (xs < 48))[:, None, None] & ((zs >= 0) & (zs < 24))[None, None, :]
        got = world[np.clip(xs, 0, 47)[:, None, None], np.arange(12)[None, :, None], np.clip(zs, 0, 23)[None, None, :]]
        return np.where(ok, got, out), (x - 8 + shift[0], shift[1], z - 8 + shift[2])

    # plan() alone walks into the pocket and has nowhere to go on to
    assert plan(box(19, 12)[0], (8.5, 3.0, 8.5), (29.5, 3.0, 8.5)) == ([], False)

    goal = (40.5 + shift[0], 3.0 + shift[1], 12.5 + shift[2])
    explorer, feet, states = Explorer(goal), (4.5 + shift[0], 3.0 + shift[1], 12.5 + shift[2]), []
    for _ in range(200):
        explorer.see(*box(math.floor(feet[0]) - shift[0], math.floor(feet[2]) - shift[2]))
        points, state = explorer.plan(feet)
        states.append(state)
        if not points:
            break
        feet = points[0]                                    # the player gets to each waypoint it is sent to
    assert feet == goal and states[0] == "exploring" and states[-1] == "goal" and "stuck" not in states
    assert explorer.plan((feet[0], feet[1] + 0.4, feet[2])) == ([], "air")
    # it found its way by remembering: planning over only what is near, or over everything, comes to the same end
    near = Explorer(goal, radius=11)
    feet = (4.5 + shift[0], 3.0 + shift[1], 12.5 + shift[2])
    for _ in range(300):
        near.see(*box(math.floor(feet[0]) - shift[0], math.floor(feet[2]) - shift[2]))
        points, state = near.plan(feet)
        if not points:
            break
        feet = points[0]
    assert feet == goal and state == "goal"

    # a room with no way out: once all of it has been seen there is nothing left to try
    room = np.zeros((17, 12, 17), dtype=np.int8)
    room[:, :3] = STONE
    room[5:12, 3:8, 5:12] = STONE
    room[6:11, 3:8, 6:11] = AIR
    shut = Explorer((30.5, 3.0, 8.5))
    shut.see(room, (0, 0, 0))
    assert shut.plan((8.5, 3.0, 8.5)) == ([], "stuck")


def test_fall_damage():
    # a fall of up to 3 blocks does no harm; each whole block beyond costs a health point, as in the game
    def fall(height, jump=False):
        env = make(lambda env: env.fill(4, 5, 1, height + 1, 2, 3, STONE), size=(16, 40, 16))
        env.pos, env.on_ground = [4.5, height + 1.0, 2.5], True
        for tick in range(300):
            _, _, terminated, _, info = env.step(act(env, forward=1, jump=jump and tick == 0))
            if terminated or (env.on_ground and env.pos[1] < 1.5):
                break
        return info["health"], info["dead"]
    assert fall(3) == (20, False) and fall(4) == (19, False) and fall(7) == (16, False)
    # a jump rises 1.25 blocks first: off a 3-block edge that makes a fall of 4.25, off a 2-block edge 3.25
    assert fall(3, jump=True) == (19, False) and fall(2, jump=True) == (20, False)
    assert fall(23) == (0, True) and fall(22) == (1, False)
    # the option off: no harm from any height
    env = make(size=(16, 40, 16), fall_damage=False)
    env.pos = [4.5, 30.0, 2.5]
    for _ in range(100):
        _, _, _, _, info = env.step(act(env))
    assert info["health"] == 20 and env.on_ground
    # each point lost costs the task's damage_penalty, once
    env = make(size=(16, 40, 16), shaping="none")
    env.pos, rewards = [4.5, 6.0, 2.5], []
    for _ in range(40):
        rewards.append(env.step(act(env))[1])
    assert env.health == 18 and abs(sum(rewards) + 40 * env.step_penalty + 2 * env.task.damage_penalty) < 1e-9


def test_terrain():
    rng = np.random.default_rng(0)
    for style in STYLES:
        blocks = make_terrain(rng, (40, 48, 40), style)
        assert blocks[:, 0].all() and not blocks[:, -8:].any()             # a floor everywhere, room above
        ground = Ground(blocks)
        assert len(ground.xyz) >= 1600                                    # somewhere to stand in every column
    # an episode: same seed, same episode; other worlds for a test than for training
    env = MinecraftEnv(task="terrain", action_repeat=2, max_steps=600)
    first, _ = env.reset(seed=3)
    assert env.size == (40, 48, 40) and env.on_ground and len(env.waypoints) >= 1
    blocks, points = env.blocks.copy(), list(env.waypoints)
    again, _ = env.reset(seed=3)
    assert np.array_equal(first, again) and np.array_equal(blocks, env.blocks) and points == env.waypoints
    other = MinecraftEnv(task="terrain", task_kwargs={"first": 1000}, action_repeat=2, max_steps=600)
    other.reset(seed=3)
    assert not np.array_equal(blocks, other.blocks)
    # a course built after a terrain episode gets the environment's own world size back
    mixed = MinecraftEnv(task="terrain")
    mixed.reset(seed=0)
    mixed.task = TASKS["chain"]()
    mixed.reset(seed=0)
    assert mixed.size == (32, 8, 32) and mixed.blocks.shape == (32, 8, 32)
    # walking the route's cells in order ends the episode as a success, and the waypoint is always ahead
    env.reset(seed=4)
    task = env.task
    cells, _ = task.routes.route(task.at)
    for i in cells[1:]:
        x, y, z = task.ground.xyz[i]
        env.pos, env.on_ground = [x + 0.5, float(y), z + 0.5], True
        task.update(env)
        assert task.at == i or task.done
    assert task.finished(env)


def test_wall_margin():
    # 3-block neo courses keep the wall 6 blocks from the world's edge; other chains are as they were
    for task, least in (("neo3only", 6), ("neo3back", 6)):
        env = neo3_env(task)
        for seed in range(60):
            env.reset(seed=seed)
            x0, x1, z0, z1, _ = env.task.walls[0]
            assert min(x0, 31 - x1, z0, 31 - z1) >= least
    env, near = MinecraftEnv(task="neos"), 0
    for seed in range(60):
        env.reset(seed=seed)
        near += any(min(x0, 31 - x1, z0, 31 - z1) < 6 for x0, x1, z0, z1, _ in env.task.walls)
    assert near > 0


def test_curriculum_waits_for_every_group():
    # The frontier moves only when the worst group of courses passes, whatever the average is
    from curriculum import BackwardCurriculum

    class Model:                                 # a stand-in for what SB3 hands a callback
        logger = type("Log", (), {"record": lambda self, *args: None})()

        def get_env(self):
            return type("Envs", (), {"env_method": lambda self, *args: [44]})()

    cb = BackwardCurriculum(threshold=0.5, min_episodes=50, min_group=15)
    cb.model = Model()
    cb._on_training_start()
    assert cb.index == 43

    def round_of(rates):
        cb.locals = {"dones": [True] * 100, "infos": [{"demo_start": cb.index, "demo_group": g, "is_success": i < 20 * r}
                                                        for g, r in enumerate(rates) for i in range(20)]}
        cb._on_step()
        cb._on_rollout_end()

    round_of([1.0, 1.0, 1.0, 0.0, 0.0])          # 60% on average, two groups at nothing
    assert cb.index == 43
    round_of([0.6, 0.6, 0.6, 0.6, 0.6])
    assert cb.index == 42


def test_anchor_course_groups():
    # The anchor sorts courses by which task of a mix built them and by height: 0, 1, or 2 and above
    from anchor import course_group

    env = MinecraftEnv(task="mixall", grid="front", grid_frame="agent")
    groups = set()
    for seed in range(300):
        env.reset(seed=seed)
        group = course_group(env)
        task = env.task.current
        assert group[0] == env.task.tasks.index(task) and group[-1] in (0, 1, 2)
        assert len(group) == (3 if hasattr(task, "current") else 2)        # the 3-block neo is a mix inside the mix
        groups.add(group)
    assert len(groups) == 18                                               # 6 kinds of course, 3 heights each


def speed():
    env = MinecraftEnv(task="parkour")
    env.reset(seed=0)
    n = 20_000
    start = time.perf_counter()
    for _ in range(n):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()
    rate = n / (time.perf_counter() - start)
    print(f"speed: {rate:,.0f} decisions per second ({rate * env.action_repeat:,.0f} game ticks)")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    speed()
