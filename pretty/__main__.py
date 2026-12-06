"""Record a trained policy and render it as an isometric video.

    uv run -m pretty ppo_climb_seed42 --episodes 3

writes demo/<run>/pretty.mp4 and demo/<run>/pretty.gif.

--ghosts 10 shows ten attempts at once on each layout (written to
pretty_ghosts10.mp4/.gif): one solid figure that always takes the policy's
most likely action, and nine see-through ones that sample their actions from
the policy, which is how it behaves during training.

--respawn 10 gives the policy up to ten second chances on each layout: when
it dies it is put back on the last waypoint it reached and carries on. From a
respawn it samples its actions until it reaches the next waypoint (taking the
most likely action again from the same spot would mostly fail the same way),
then goes back to its most likely actions. Only for tasks with waypoints.

--router picks the route on sprawl and scatter courses, where there is more
than one: spine (the default: the route the course was built around), fewest
(fewest moves), safest (the route the run's success model rates best; fit it
first with plan_eval.py) or random. All but spine plan again when the player
lands off the route.

    uv run -m pretty ppo_mixstack_fast_seed0 --task scatter --router safest --include-failures

The environment is rebuilt from the options train.py saved with the run
(runs/<run>/env.json), because the policy only makes sense on the observations
it learned from. --env '{...}' uses other MinecraftEnv options instead.
--zoom follow (the default) keeps a close camera on the player; --tile sets
how close. --zoom path shows the part of the world the player crosses with a
fixed camera, and --zoom full shows the whole grid.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

import run_options
from env import MinecraftEnv

from . import assets
from .player import Animator
from .render import IsoRenderer

FPS = 20                # one frame per game tick
PAUSE_TICKS = 30        # hold at the end of each episode
DEATH_TICKS = 12        # hold on a death before the respawn
GHOST_OPACITY = 0.55    # how solid the sampled attempts look
FADE_TICKS = 12         # how long a failed attempt takes to fade out
SPRINT, SNEAK, JUMP = (86, 156, 255), (255, 190, 80), (255, 255, 255)
GOOD, BAD, WAYPOINT = (96, 220, 120), (255, 110, 96), (255, 225, 60)

parser = argparse.ArgumentParser(prog="python -m pretty")
parser.add_argument("run_name", nargs="?", help="folder name inside runs/, e.g. ppo_parkour_seed5")
parser.add_argument("--run", help="same as the first argument")
parser.add_argument("--task", help="task name (default: the one saved with the run)")
parser.add_argument("--router", choices=["spine", "fewest", "safest", "random"], default="spine",
                    help="on sprawl and scatter courses, how the route is chosen (see above)")
parser.add_argument("--env", help="JSON of MinecraftEnv options, to use instead of the ones saved "
                                  "with the run ('{}' for the environment's own defaults)")
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--ghosts", type=int, default=1,
                    help="attempts shown together on each layout: the first takes the policy's most "
                         "likely action each step, the rest sample from it and are drawn see-through")
parser.add_argument("--respawn", type=int, default=0,
                    help="second chances per layout: after a death, start again from the last waypoint reached")
parser.add_argument("--first-seed", type=int, default=20_000, help="seed of the first layout tried")
parser.add_argument("--include-failures", action="store_true",
                    help="keep failed episodes too (default: successful ones only)")
parser.add_argument("--out", help="write to this path (no extension) instead of demo/<run>/pretty...")
parser.add_argument("--max-seconds", type=float,
                    help="show at most this much of each episode (for policies that stand around until the time limit)")
parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="turn the camera around the world by this many degrees (180 = view from behind)")
parser.add_argument("--zoom", choices=["follow", "path", "full"], default="follow")
parser.add_argument("--tile", type=int, default=48,
                    help="with --zoom follow: half the width of a block on screen, in pixels")
parser.add_argument("--jar", help="Minecraft version jar to read textures from "
                                   "(default: the newest one installed)")
parser.add_argument("--plain", action="store_true",
                    help="use the made-up textures instead of the game's")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=800)
parser.add_argument("--gif-width", type=int, default=560)
args = parser.parse_args()
args.run = args.run or args.run_name
if not args.run:
    parser.error("name a run, e.g. python -m pretty ppo_parkour_seed5")


class RecordingEnv(MinecraftEnv):
    """MinecraftEnv that remembers the player's state and any block changes
    after every game tick (not just every decision)."""

    recording = False
    deaths = 0

    def start_recording(self):
        self.recording = True
        self.deaths = 0
        self.frames = []
        self._changes = []
        self._capture()

    def respawn(self):
        for _ in range(DEATH_TICKS):        # stay on the death for a moment
            self._capture()
        self.deaths += 1
        obs = super().respawn()
        self._capture()
        return obs

    def _capture(self):
        self.frames.append({"pos": tuple(self.pos), "yaw": self.yaw, "pitch": self.pitch,
                            "on_ground": self.on_ground, "sprinting": self.sprinting,
                            "sneaking": self.sneaking, "waypoint": self.waypoint_index,
                            "deaths": self.deaths, "dead": self.dead,
                            "changes": self._changes})
        self._changes = []

    def set_block(self, x, y, z, block):
        super().set_block(x, y, z, block)
        if self.recording:
            self._changes.append((x, y, z, block))

    def _tick(self, *inputs):
        super()._tick(*inputs)
        if self.recording:
            self.task.update(self)      # step() does this right after the tick; do it now so the frame has the new waypoint
            self._capture()


# ------------------------------------------------------------ record episodes

saved_task, env_options = run_options.load(args.run)
task = args.task or saved_task or args.run.split("_")[1]     # older runs: the task is in the name
if args.env:
    env_options = json.loads(args.env)
if args.router != "spine":
    if not task.startswith(("sprawl", "scatter")):
        parser.error(f"--router is for sprawl and scatter courses; the task here is {task}")
    import planner
    if args.router == "safest":
        saved = Path("runs") / args.run / ("planner.json" if task.startswith("sprawl") else "planner_scatter.json")
        if not saved.exists():
            raise SystemExit(f"No success model at {saved}. Fit one with: "
                             f"uv run plan_eval.py {args.run} --task {'sprawl' if task.startswith('sprawl') else 'scatter'}")
        router = planner.safest(planner.SuccessModel.load(saved))
    else:
        router = {"fewest": planner.fewest, "random": "random"}[args.router]
    env_options = env_options | {"task_kwargs": env_options.get("task_kwargs", {}) | {"router": router}}
model = PPO.load(f"runs/{args.run}/model", device="cpu")
env = RecordingEnv(task=task, **env_options)
if model.observation_space.shape != env.observation_space.shape:
    raise SystemExit(
        f"This model expects observations of shape {model.observation_space.shape} but the "
        f"environment gives {env.observation_space.shape}. Pass --env with the options it was trained with, "
        f"e.g. --env '{{}}' for a model trained on the environment's defaults.")

def play(seed, deterministic):
    """Run one episode on the layout for this seed and return its recording."""
    env.recording = False
    obs, info = env.reset(seed=seed)
    layout = env.blocks.copy()
    env.start_recording()
    retrying = None                 # after a respawn: the waypoint it has to pass before it stops sampling
    while True:
        best = deterministic and (retrying is None or env.waypoint_index > retrying)
        action, _ = model.predict(obs, deterministic=best)
        obs, reward, terminated, truncated, info = env.step(action)
        if info["dead"] and env.deaths < args.respawn:
            retrying = env.waypoint_index
            obs = env.respawn()
            continue
        if terminated or truncated:
            break
    return {"frames": env.frames, "success": bool(info["is_success"]), "dead": bool(info["dead"]),
            "blocks": layout, "goal": tuple(env.goal), "waypoints": list(env.waypoints), "deaths": env.deaths}


episodes = []
seed = args.first_seed
while len(episodes) < args.episodes and seed < args.first_seed + 50 * args.episodes:
    # The first attempt always takes the policy's most likely action. Ghosts
    # sample their actions from the policy instead, so each one goes a little
    # differently over the same layout.
    torch.manual_seed(seed)
    attempts = [play(seed, deterministic=True)]
    attempts += [play(seed, deterministic=False) for _ in range(args.ghosts - 1)]
    wins = sum(a["success"] for a in attempts)
    if args.ghosts > 1 or wins or args.include_failures:
        episodes.append({"blocks": attempts[0]["blocks"], "goal": attempts[0]["goal"],
                         "attempts": attempts, "seed": seed})
        longest = max(len(a["frames"]) for a in attempts) - 1
        respawns = f"{sum(a['deaths'] for a in attempts)} respawns, " if args.respawn else ""
        print(f"seed {seed}: {wins}/{len(attempts)} reached the goal, {respawns}"
              f"{sum(a['dead'] for a in attempts)} died, longest {longest} ticks ({longest / FPS:.1f} s)")
    seed += 1

if not episodes:
    raise SystemExit("No episodes to show (the policy never succeeded; try --include-failures).")

def quarter_turn(episode):
    """Turn a recorded episode a quarter turn about the vertical axis. The
    camera never moves; the world is turned under it instead, which looks the
    same. A point (x, z) goes to (Z - z, x) and every yaw gains 90 degrees."""
    Z = episode["blocks"].shape[2]
    for attempt in episode["attempts"]:
        for frame in attempt["frames"]:
            x, y, z = frame["pos"]
            frame["pos"] = (Z - z, y, x)
            frame["yaw"] += 90.0
            frame["changes"] = [(Z - 1 - cz, cy, cx, block) for cx, cy, cz, block in frame["changes"]]
    x, y, z = episode["goal"]
    episode["goal"] = (Z - z, y, x)
    episode["blocks"] = np.ascontiguousarray(episode["blocks"].transpose(2, 1, 0)[::-1])


for episode in episodes:
    for _ in range(args.rotate // 90):
        quarter_turn(episode)

# --------------------------------------------------------------------- render

ffmpeg = shutil.which("ffmpeg")
if ffmpeg is None:
    raise SystemExit("ffmpeg is needed to write the video (brew install ffmpeg).")

out = Path("demo") / args.run
out.mkdir(parents=True, exist_ok=True)
name = "pretty" if args.ghosts == 1 else f"pretty_ghosts{args.ghosts}"
if args.rotate:
    name += f"_rot{args.rotate}"
if args.out:
    out, name = Path(args.out).parent, Path(args.out).name
    out.mkdir(parents=True, exist_ok=True)
video = out / f"{name}.mp4"
size = (args.width - args.width % 2, args.height - args.height % 2)
encoder = subprocess.Popen(
    [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(video)],
    stdin=subprocess.PIPE)

game = None if args.plain else assets.load(args.jar)
print(f"textures: {game['source']}" if game else "textures: made-up (no Minecraft install used)")
renderer = IsoRenderer(size, game)
for number, episode in enumerate(episodes, start=1):
    blocks = episode["blocks"].copy()
    attempts = episode["attempts"]
    longest = max(len(a["frames"]) for a in attempts)
    if args.max_seconds:
        longest = min(longest, int(args.max_seconds * FPS))
    X, Y, Z = blocks.shape

    follow = args.zoom == "follow"
    if args.zoom == "path":
        path = np.array([f["pos"] for a in attempts for f in a["frames"]] + [episode["goal"]], dtype=float)
        low, high = path.min(axis=0) - (4, 1, 4), path.max(axis=0) + (4, 3, 4)
        corners = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    else:
        top = int(np.nonzero(blocks)[1].max()) + 3
        corners = [(x, y, z) for x in (0, X) for y in (0, top) for z in (0, Z)]
    if follow:      # a big picture of the whole world; each frame is a window cut out of it
        renderer.fit_canvas(corners, args.tile - args.tile % 2, pad=(size[0] // 2, size[1] // 2))
        camera = None
    else:
        renderer.size = size
        renderer.fit(corners)

    backgrounds = {}
    animators = [Animator(a["frames"][0]) for a in attempts]
    title = (f"{args.run}   episode {number}/{len(episodes)}   seed {episode['seed']}", False, (230, 230, 240))
    image = None
    for tick in range(longest):
        changes = attempts[0]["frames"][tick]["changes"] if tick < len(attempts[0]["frames"]) else []
        if changes:                         # only the first attempt's block changes are shown
            for x, y, z, block in changes:
                blocks[x, y, z] = block
            backgrounds.clear()
        lava = renderer.lava_frame(tick)
        if lava not in backgrounds:
            backgrounds[lava] = renderer.background(blocks, lava)

        players, active, reached, died = [], [], 0, 0
        for index, (attempt, animator) in enumerate(zip(attempts, animators)):
            frames = attempt["frames"]
            state = frames[min(tick, len(frames) - 1)]
            over = tick - (len(frames) - 1)                 # ticks since this attempt ended
            animator.update(state)
            opacity = 1.0 if index == 0 else GHOST_OPACITY
            if over >= 0:
                reached += attempt["success"]
                died += attempt["dead"]
                if not attempt["success"]:                  # failed attempts fade away
                    opacity *= max(0.0, 1.0 - over / FADE_TICKS)
            else:
                active.append(state["pos"])
            players.append((state, animator.pose(state), opacity))

        # Waypoints, coloured by how far the first attempt has got: reached,
        # the one it is heading for, the one after that, and the rest
        waypoints = attempts[0]["waypoints"]
        at = players[0][0]["waypoint"]
        styles = ["done" if i < at else ("current", "next")[i - at] if i - at < 2 else "later"
                  for i in range(len(waypoints))]
        markers = list(zip(waypoints, styles))

        if len(attempts) == 1:
            state = players[0][0]
            labels = [title, ("SPRINT", state["sprinting"], SPRINT), ("SNEAK", state["sneaking"], SNEAK),
                      ("JUMP", not state["on_ground"], JUMP)]
            if waypoints:
                labels.append((f"WAYPOINT {min(at + 1, len(waypoints))}/{len(waypoints)}", False, WAYPOINT))
            if args.respawn:
                labels.append((f"DEATHS {state['deaths']}", state["dead"], BAD))
            if tick == longest - 1:
                labels.append(("REACHED GOAL", True, GOOD) if attempts[0]["success"] else ("FAILED", True, BAD))
        else:
            labels = [title, (f"{len(attempts)} attempts: 1 best-action, {len(attempts) - 1} sampled", False, JUMP),
                      (f"REACHED GOAL  {reached}", reached > 0, GOOD), (f"DIED  {died}", died > 0, BAD)]

        view = None
        if follow:      # the window's centre eases toward the middle of the players still going
            if active:
                x, y, z = np.mean(active, axis=0)
                target = np.array(renderer.project(x, y + 1.0, z))
                camera = target if camera is None else camera + (target - camera) * 0.12
            view = (int(camera[0]) - size[0] // 2, int(camera[1]) - size[1] // 2, *size)
        image = renderer.frame(backgrounds[lava], blocks, players, lava, labels, view, markers)
        encoder.stdin.write(image.tobytes())
    for _ in range(PAUSE_TICKS):
        encoder.stdin.write(image.tobytes())
    print(f"episode {number}: rendered {longest} frames")

encoder.stdin.close()
if encoder.wait() != 0:
    raise SystemExit("ffmpeg failed to write the video.")

gif = out / f"{name}.gif"
subprocess.run(
    [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-filter_complex",
     f"[0:v]fps=12,scale={args.gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];"
     f"[b][p]paletteuse=dither=none", str(gif)],
    check=True)
print(f"wrote {video} and {gif}")
