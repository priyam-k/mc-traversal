"""Record the 3-block neo demo, demos/neo3.npz, from the keys in demos/neo3_keys.txt.

    uv run record_demo.py

The run starts standing still on the first block of the run-up, facing the
wall. It is the way a player sets a hard neo up before trying it:
    1. walk forward into the wall, which fixes the distance to it
    2. sneak left, still pressing forward, to the edge of the path: sneaking
       cannot walk off, so this fixes the sideways position
    3. let go for one decision, so the slide toward the edge dies down
    4. play the keys: back up, sprint-jump, jump again on landing, curve in
The state before every decision is saved, measured from the wall (env/demo.py).
Nothing here is random, so it writes the same file every time.

No two states in the run look alike but call for different keys. The policy
has no memory: it picks its keys from the state alone, so it cannot learn
"press this the first time here and that the second". That rules out a
decision that leaves the state as it was (holding W against the wall), and a
string of waits that differ only by a slide too small to see.
"""

import numpy as np

from env import MinecraftEnv
from env.demo import DEMOS, Demo, to_local, to_world
from env.mc_env import FINE_TURN_BINS, RESTING_VY

WALL_LEN, TICKS = 3, 2
ALONG, LEFT, ON_GROUND, HIT_WALL = 0, 1, 8, 12

env = MinecraftEnv(task="neo3only", action_repeat=TICKS, turn_bins=FINE_TURN_BINS,
                   grid="front", grid_frame="agent", max_steps=10**6)
env.reset(seed=0)
wall, way = env.task.walls[0], env.task.ways[0]

start = np.zeros(14)
start[ALONG], start[5], start[ON_GROUND] = -3.5, RESTING_VY, 1
env.set_player_state(to_world(start, wall, way))

states, keys = [], []


def press(key):
    states.append(to_local(env, wall, way))
    keys.append(key)
    env.step(Demo(np.zeros((2, 14)), [key], WALL_LEN, TICKS).action(env, 0))
    return to_local(env, wall, way)


def press_while_it_moves(key):
    """Hold a key until a decision leaves the state as it was. That last
    decision did nothing, so it is not kept. (The ran-into-a-wall flag is
    left out of the comparison: the policy cannot see it.)"""
    while True:
        before = to_local(env, wall, way)
        if np.allclose(np.delete(press(key), HIT_WALL), np.delete(before, HIT_WALL), atol=1e-4):
            states.pop()
            keys.pop()
            return


press_while_it_moves([1, 0, 0, 0, 0, 0.0])                    # 1
press_while_it_moves([1, 1, 0, 0, 1, 0.0])                    # 2
press([0, 0, 0, 0, 1, 0.0])                                   # 3: one is enough for the keys to clear; none is not
setup = len(keys)
for key in np.loadtxt(DEMOS / "neo3_keys.txt"):               # 4
    now = press(list(key))
    if env.dead:
        raise SystemExit("the keys no longer clear the wall")
    if now[ON_GROUND] and now[ALONG] >= WALL_LEN + 0.3:
        break
else:
    raise SystemExit("the keys ended before it landed")
states.append(to_local(env, wall, way))

Demo(states, keys, WALL_LEN, TICKS).save("neo3")
end = states[-1]
print(f"{len(keys)} decisions ({len(keys) * TICKS / 20:.1f} s): {setup} to set up, {len(keys) - setup} for the neo")
print(f"setup spot: {states[setup][ALONG]:+.4f} from the wall, {states[setup][LEFT]:+.4f} left of the middle")
print(f"landed {end[ALONG] - WALL_LEN:.2f} past the wall, {end[LEFT]:+.2f} left of the middle")
