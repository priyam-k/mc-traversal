import json
import socket
import sys
import math
from pathlib import Path

from stable_baselines3 import PPO
import numpy as np

from env import AIR, LAVA, STONE, MinecraftEnv
from env.mc_env import FORWARD_KEYS, STRAFE_KEYS

HOST, PORT = "127.0.0.1", 4242

IDLE = {"forward": False, "backward": False, "left": False, "right": False,
        "jump": False, "sprint": False, "shift": False, "turn": 0.0, "look": 0.0}

BLOCK_IDS = np.zeros(256, dtype=np.int8)
BLOCK_IDS[ord("S")], BLOCK_IDS[ord("L")], BLOCK_IDS[ord("A")] = STONE, LAVA, AIR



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


def load_state(state, reached):
    """Put the game's blocks and player into env. `reached` is how many
    waypoints have been passed. Returns the same count, brought up to date."""
    sx, sy, sz = state["sizex"], state["sizey"], state["sizez"]
    X, Y, Z = env.size
    assert sy == Y and sx <= X and sz <= Z, "the box the mod sends has to fit the env's world"

    waypoints = []

    if state["waypointsFromServer"]:
        # server should plan and provide waypoints
        if state["goal"] is not None:
            waypoints = [state["goal"]]
    else:
        # client provides waypoints
        waypoints = state["waypoints"]

    # no waypoints = no status, reached 0/0 waypoints
    if len(waypoints) == 0:
        return 0, 0
    # correct from block position to top face center position
    waypoints = [(wp[0]+0.5, wp[1]+1, wp[2]+0.5) for wp in waypoints]
    
    # The box goes in the middle of the env's world. `off` is what to take
    # away from a game coordinate to get an env coordinate.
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

    # A waypoint is reached by standing on its block (as ChainTask._standing_on).
    # Later ones are checked first, so a skipped waypoint is not waited for.
    for i in range(len(waypoints) - 1, reached - 1, -1):
        wx, wy, wz = waypoints[i]
        if (state["onGround"] and wy - 1e-6 <= state["y"] <= wy + 1.0 + 1e-6
                and abs(state["x"] - wx) < 0.8 and abs(state["z"] - wz) < 0.8):
            reached = i + 1
            break

    env.waypoints = [(x - off[0], y - off[1], z - off[2]) for x, y, z in waypoints]
    env.waypoint_index = reached
    gx, gy, gz = env.waypoints[-1]
    env.goal = (math.floor(gx), math.floor(gy), math.floor(gz))
    
    return reached, len(waypoints)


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
        reached = 0
        tickParity = True
        with conn, conn.makefile("rw", encoding="utf-8", newline="\n") as f:
            for line in f:
                before = reached
                reached, total_waypoints = load_state(json.loads(line), reached)
                if reached != before:
                    print(f"reached waypoint {reached} of {total_waypoints}")
                if reached >= total_waypoints:
                    reply = IDLE
                else:
                    if tickParity:
                        action, _ = model.predict(env._get_obs(), deterministic=True)

                    reply = keys(action)

                f.write(json.dumps({**reply, "reached": reached}) + "\n")
                f.flush()

                tickParity = not tickParity
        print("mod disconnected")


if __name__ == "__main__":
    serve()