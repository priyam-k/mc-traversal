import json
import socket
import sys
import math
from pathlib import Path

from stable_baselines3 import PPO
import numpy as np

from env import AIR, LAVA, STONE, MinecraftEnv
from env.mc_env import FORWARD_KEYS, STRAFE_KEYS
from env.pathfind import Explorer, Ground, plan

HOST, PORT = "127.0.0.1", 4242

IDLE = {"forward": False, "backward": False, "left": False, "right": False,
        "jump": False, "sprint": False, "shift": False, "turn": 0.0, "look": 0.0}

BLOCK_IDS = np.zeros(256, dtype=np.int8)
BLOCK_IDS[ord("S")], BLOCK_IDS[ord("L")], BLOCK_IDS[ord("A")] = STONE, LAVA, AIR

REACH = 0.8     # how close to the goal counts as there (as terrain training)
EXPLORE = True  # with a goal: explore for a way round (True), or only ever head straight for the goal (False).
                # The mod can say which in each message ("explore": true or false); this is for when it does not.
CROUCH = True  # whether the policy's sneak key is passed on. Off: a crouching player can get stuck on an edge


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
    """Put the game's blocks and player into env. Returns (off, box, corner).
    `off` is what to take away from a game coordinate to get an env coordinate.
    `box` is the blocks the mod sent, as box[x, y, z], and `corner` is where
    box[0, 0, 0] is in the game."""
    sx, sy, sz = state["sizex"], state["sizey"], state["sizez"]
    if env.size[1] != sy:
        env.resize((env.size[0], sy, env.size[2]))    # the env's world is as tall as the box the mod sends
    X, Y, Z = env.size
    assert sx <= X and sz <= Z, "the box the mod sends has to fit the env's world"

    # The box goes in the middle of the env's world
    ax, az = (X - sx) // 2, (Z - sz) // 2
    off = (math.floor(state["x"]) + state["originx"] - ax,
           math.floor(state["y"]) + state["originy"],
           math.floor(state["z"]) + state["originz"] - az)

    # The mod writes the blocks with x changing fastest, then y, then z
    letters = np.frombuffer(state["blocks"].encode(), dtype=np.uint8).reshape(sz, sy, sx)
    box = BLOCK_IDS[letters.transpose(2, 1, 0)]
    env.blocks[:] = AIR
    env.blocks[ax:ax + sx, :, az:az + sz] = box
    env._rebuild_obs_world()

    env.pos = [state["x"] - off[0], state["y"] - off[1], state["z"] - off[2]]
    env.vel = [state["vx"], state["vy"], state["vz"]]
    env.yaw = (state["yaw"] + 180.0) % 360.0 - 180.0
    env.pitch = state["pitch"]
    env.on_ground, env.sprinting, env.sneaking = state["onGround"], state["sprinting"], state["sneaking"]
    env.height = state["height"]
    return off, box, (off[0] + ax, off[1], off[2] + az)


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


def direct(goal, off):
    """A plan with no memory and no exploring: through the box the mod just
    sent, to the cell in it nearest the goal. It stops at a dead end where the
    explorer would go and look for another way. Returns what Explorer.plan does."""
    points, arrives = plan(env.blocks, env.pos, tuple(g - o for g, o in zip(goal, off)))    # env coordinates
    if points:
        return [(x + off[0], y + off[1], z + off[2]) for x, y, z in points], "goal"
    if Ground(env.blocks).under(*env.pos) is None:
        return [], "air"
    return [], "goal" if arrives else "stuck"   # standing where the route ends


def follow_plan(state, off, route, explorer, box, corner):
    """A goal placed in the mod: head for it by way of the explorer's route.
    `explorer` remembers every box it has been shown, so it can go round what
    is in the way (None when there is no goal). `route` is the last plan, as
    feet points in game coordinates. Returns (route, status); the policy drives
    while the status is "going" (to the goal) or "exploring" (to the edge of
    what has been seen, to look for a way). With exploring turned off it only
    ever heads for the goal (see direct)."""
    if explorer is None:
        return [], "no goal"
    goal = explorer.goal        # the middle of the goal block's top face

    # there: standing level with the goal and within REACH of it (as TerrainTask.update)
    if (state["onGround"] and abs(state["y"] - goal[1]) < 1e-3
            and math.hypot(state["x"] - goal[0], state["z"] - goal[2]) < REACH):
        return [], "arrived"

    explore = state.get("explore", EXPLORE)
    if explore:
        explorer.see(box, corner)
        points, what = explorer.plan((state["x"], state["y"], state["z"]))    # game coordinates in and out
    else:
        points, what = direct(goal, off)
    if what == "stuck":
        # no way to the goal, and (when exploring) nowhere left to look for one
        return [], "no way on from here"
    if points:
        route = points
    elif what == "goal":
        # standing on the goal's own block but not yet within REACH of its middle
        route = [goal]
    # otherwise ("air") the player is not standing on anything: keep heading for the last plan

    if not route:
        return [], "waiting to land"
    set_waypoints(route, off, 0)    # a plan starts from where the player stands, so none of it is behind
    # explorer.target is the edge being headed for, None when the route goes to the goal
    return route, "exploring" if explore and explorer.target is not None else "going"


def keys(action):
    """The policy's nine numbers as the keys and turns the mod applies (as MinecraftEnv.step)."""
    a = np.asarray(action).astype(int).ravel()
    forward, strafe = FORWARD_KEYS[a[0]], STRAFE_KEYS[a[1]]
    return {"forward": forward > 0, "backward": forward < 0, "left": strafe > 0, "right": strafe < 0,
            "jump": bool(a[2]), "sprint": bool(a[3]), "shift": bool(a[4]) and CROUCH,
            "turn": env.turn_bins[a[7]], "look": env.turn_bins[a[8]]}


def serve():
    server = socket.create_server((HOST, PORT))
    print(f"listening on port {PORT}; a decision lasts {env.action_repeat} ticks")
    while True:
        conn, _ = server.accept()
        print("mod connected")
        reached, route, status = 0, [], None
        goal, explorer = None, None     # the goal block the explorer was made for
        hold = 0        # ticks the current decision still has to run
        with conn, conn.makefile("rw", encoding="utf-8", newline="\n") as f:
            for line in f:
                state = json.loads(line)
                off, box, corner = load_player(state)

                if state["waypointsFromServer"]:
                    if state["goal"] != goal:
                        # a new goal: a new explorer (what it gave up on was for the old goal), and no route yet
                        goal, route = state["goal"], []
                        explorer = None if goal is None else Explorer((goal[0] + 0.5, goal[1] + 1, goal[2] + 0.5))
                    before = status
                    route, status = follow_plan(state, off, route, explorer, box, corner)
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
                if status in ("going", "exploring"):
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
