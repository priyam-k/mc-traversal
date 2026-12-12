import json
import socket
import sys
import math
from pathlib import Path

from stable_baselines3 import PPO
import numpy as np

from env import AIR, LAVA, STONE, MinecraftEnv
from env.mc_env import FORWARD_KEYS, STRAFE_KEYS
from env.pathfind import Ground, plan

HOST, PORT = "127.0.0.1", 4242

IDLE = {"forward": False, "backward": False, "left": False, "right": False,
        "jump": False, "sprint": False, "shift": False, "turn": 0.0, "look": 0.0}

BLOCK_IDS = np.zeros(256, dtype=np.int8)
BLOCK_IDS[ord("S")], BLOCK_IDS[ord("L")], BLOCK_IDS[ord("A")] = STONE, LAVA, AIR

REACH = 0.8     # how close to the goal counts as there (as terrain training)


run = Path(sys.argv[1]) # run dir
saved = json.loads((run / "env.json").read_text()) # env file

env = MinecraftEnv(task=saved["task"], **saved["env"])
env.reset(seed=0)
env.resize((32, 8, 32))

model = PPO.load(run / "model", device="cpu")

# check observation space lines up
if model.observation_space.shape != env.observation_space.shape:
    raise SystemExit(f"model expects {model.observation_space.shape}, env gives {env.observation_space.shape}")
# dummy call to warm up model (first is slow)
model.predict(env._get_obs(), deterministic=True)


def load_player(state):
    """Put the game's blocks and player into env. Returns `off`: what to take
    away from a game coordinate to get an env coordinate."""
    sx, sy, sz = state["sizex"], state["sizey"], state["sizez"]
    X, Y, Z = env.size
    assert sy == Y and sx <= X and sz <= Z, "the box the mod sends has to fit the env's world"

    # The box goes in the middle of the env's world
    ax, az = (X - sx) // 2, (Z - sz) // 2
    off = (math.floor(state["x"]) + state["originx"] - ax,
           math.floor(state["y"]) + state["originy"],
           math.floor(state["z"]) + state["originz"] - az)

    # The mod writes the blocks with x changing fastest, then y, then z
    letters = np.frombuffer(state["blocks"].encode(), dtype=np.uint8).reshape(sz, sy, sx)
    env.blocks[:] = AIR
    env.blocks[ax:ax + sx, :, az:az + sz] = BLOCK_IDS[letters.transpose(2, 1, 0)]
    env._rebuild_obs_world()

    env.pos = [state["x"] - off[0], state["y"] - off[1], state["z"] - off[2]]
    env.vel = [state["vx"], state["vy"], state["vz"]]
    env.yaw = (state["yaw"] + 180.0) % 360.0 - 180.0
    env.pitch = state["pitch"]
    env.on_ground, env.sprinting, env.sneaking = state["onGround"], state["sprinting"], state["sneaking"]
    env.height = state["height"]
    return off


def set_waypoints(points, off, index):
    """Give env the points to head for. They are feet points in game coordinates."""
    env.waypoints = [(x - off[0], y - off[1], z - off[2]) for x, y, z in points]
    env.waypoint_index = index
    gx, gy, gz = env.waypoints[-1]
    env.goal = (math.floor(gx), math.floor(gy), math.floor(gz))


def follow_waypoints(state, off, reached):
    """Waypoints placed by hand in the mod. `reached` is how many have been
    passed. Returns that count brought up to date, and how many there are."""
    # from block position to the middle of the block's top face
    waypoints = [(x + 0.5, y + 1, z + 0.5) for x, y, z in state["waypoints"]]

    # A waypoint is reached by standing on its block (as ChainTask._standing_on).
    # Later ones are checked first, so a skipped waypoint is not waited for.
    for i in range(len(waypoints) - 1, reached - 1, -1):
        wx, wy, wz = waypoints[i]
        if (state["onGround"] and wy - 1e-6 <= state["y"] <= wy + 1.0 + 1e-6
                and abs(state["x"] - wx) < 0.8 and abs(state["z"] - wz) < 0.8):
            reached = i + 1
            break

    if waypoints:
        set_waypoints(waypoints, off, reached)
    return reached, len(waypoints)


def follow_plan(state, off, route):
    """A goal placed in the mod: plan a route towards it through the blocks in
    the box, and head for that. `route` is the last plan, as feet points in
    game coordinates. Returns (route, status); the policy drives only while
    the status is "going"."""
    if state["goal"] is None:
        return [], "no goal"

    # from block position to the middle of the block's top face
    gx, gy, gz = state["goal"]
    goal = (gx + 0.5, gy + 1, gz + 0.5)

    # there: standing level with the goal and within REACH of it (as TerrainTask.update)
    if (state["onGround"] and abs(state["y"] - goal[1]) < 1e-3
            and math.hypot(state["x"] - goal[0], state["z"] - goal[2]) < REACH):
        return [], "arrived"

    # plan() works in env coordinates. The goal is usually outside the box:
    # the route then ends at the cell nearest it that can be reached.
    points, arrives = plan(env.blocks, env.pos, tuple(g - o for g, o in zip(goal, off)))

    if points:
        # kept in game coordinates, because `off` changes as the player moves
        route = [(x + off[0], y + off[1], z + off[2]) for x, y, z in points]
    elif state["onGround"] and Ground(env.blocks).under(*env.pos) is not None:
        # standing where the route ends, and that is not the goal
        return [], "no way on from here"
    # otherwise the player is in the air, or on the one tick after walking off
    # an edge when the game still calls it on the ground (the tick an edge jump
    # is made on): keep heading for the last plan

    if not route:
        return [], "waiting to land"
    set_waypoints(route, off, 0)    # a plan starts from where the player stands, so none of it is behind
    return route, "going"


def keys(action):
    """The policy's nine numbers as the keys and turns the mod applies (as MinecraftEnv.step)."""
    a = np.asarray(action).astype(int).ravel()
    forward, strafe = FORWARD_KEYS[a[0]], STRAFE_KEYS[a[1]]
    return {"forward": forward > 0, "backward": forward < 0, "left": strafe > 0, "right": strafe < 0,
            "jump": bool(a[2]), "sprint": bool(a[3]), "shift": bool(a[4]),
            "turn": env.turn_bins[a[7]], "look": env.turn_bins[a[8]]}


def serve():
    server = socket.create_server((HOST, PORT))
    print(f"listening on port {PORT}; a decision lasts {env.action_repeat} ticks")
    while True:
        conn, _ = server.accept()
        print("mod connected")
        reached, route, status = 0, [], None
        hold = 0        # ticks the current decision still has to run
        with conn, conn.makefile("rw", encoding="utf-8", newline="\n") as f:
            for line in f:
                state = json.loads(line)
                off = load_player(state)

                if state["waypointsFromServer"]:
                    before = status
                    route, status = follow_plan(state, off, route)
                    if status != before:
                        print(status)
                    # the mod draws waypoints as blocks: the block under each feet point
                    extra = {"reached": 0,
                             "waypoints": [[math.floor(x), round(y) - 1, math.floor(z)] for x, y, z in route]}
                else:
                    before = reached
                    reached, total = follow_waypoints(state, off, reached)
                    if reached != before:
                        print(f"reached waypoint {reached} of {total}")
                    status = "no waypoints" if total == 0 else "arrived" if reached >= total else "going"
                    extra = {"reached": reached}

                # the status says why the policy is or is not driving, so the mod need not guess
                extra["status"] = status
                if status == "going":
                    if hold == 0:
                        action, _ = model.predict(env._get_obs(), deterministic=False)
                        hold = env.action_repeat
                    hold -= 1
                    reply = keys(action)
                else:
                    reply, hold = IDLE, 0

                f.write(json.dumps({**reply, **extra}) + "\n")
                f.flush()
        print("mod disconnected")


if __name__ == "__main__":
    serve()
