"""Record a trained policy and export it as a GIF and a Minecraft datapack.

    uv run replay.py --run ppo_parkour_seed1 --episodes 3

writes into demo/<run>/:
    demo.gif         top-down animation of the episodes
    agent_replay/    a Minecraft Java datapack that rebuilds each episode's
                     world and moves you along the agent's recorded path

The datapack is a replay of what the policy did in the simulator, shown in
Minecraft. The policy is not controlling the game.

Using the datapack:
    1. Create a creative, superflat world with cheats on.
    2. Copy the agent_replay folder into that world's "datapacks" folder
       (Singleplayer > Edit > Open World Folder), then run /reload in game.
    3. Stand where you want the arena, run /function replay:start
    4. /function replay:stop ends it early and puts you back in creative.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import DDPG, PPO, SAC

import run_options
from env import AIR, DIAMOND, LAVA, STONE, MinecraftEnv

ALGORITHMS = {"ppo": PPO, "sac": SAC, "ddpg": DDPG}
BLOCK_NAMES = {AIR: "air", STONE: "stone", DIAMOND: "diamond_block", LAVA: "lava"}
WALK_RED, SPRINT_BLUE, WHITE, PANEL = (220, 40, 40), (37, 125, 224), (255, 255, 255), (20, 20, 30)
SNEAK_AMBER = (255, 190, 80)
PAUSE_TICKS = 30        # hold at the end of each episode (1.5 s)

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True, help="folder name inside runs/, e.g. ppo_parkour_seed1")
parser.add_argument("--env", help="JSON of MinecraftEnv options, to use instead of the ones saved "
                                  "with the run ('{}' for the environment's own defaults)")
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--first-seed", type=int, default=20_000, help="seed of the first layout tried")
parser.add_argument("--include-failures", action="store_true",
                    help="keep failed episodes too (default: successful ones only)")
parser.add_argument("--level-view", action="store_true",
                    help="in the datapack, keep the camera level instead of using the agent's "
                         "recorded up/down look angle (the path and turning are unchanged)")
args = parser.parse_args()


class RecordingEnv(MinecraftEnv):
    """MinecraftEnv that remembers the player's pose, the picture and any
    block changes after every game tick (not just every decision)."""

    recording = False

    def start_recording(self):
        self.recording = True
        self.frames = []
        self._changes = []
        self._capture()

    def _capture(self):
        self.frames.append({
            "pos": tuple(self.pos), "yaw": self.yaw, "pitch": self.pitch,
            "changes": self._changes, "image": self._picture(),
        })
        self._changes = []

    def _picture(self):
        """The top-down view with the player's state drawn on it: the dot is
        blue while sprinting (red otherwise), it gets a white ring while in
        the air, and two labels in the corner light up to match."""
        image = Image.fromarray(self.render())
        draw = ImageDraw.Draw(image)
        scale = image.width / self.size[0]                  # pixels per block
        x, z = self.pos[0] * scale, self.pos[2] * scale
        airborne = not self.on_ground
        radius = 0.35 * scale
        if airborne:
            ring = radius + 0.2 * scale
            draw.ellipse([x - ring, z - ring, x + ring, z + ring], outline=WHITE, width=3)
        dot = SPRINT_BLUE if self.sprinting else WALK_RED
        draw.ellipse([x - radius, z - radius, x + radius, z + radius], fill=dot)
        yaw = np.radians(self.yaw)                          # facing line, redrawn on top
        draw.line([x, z, x - np.sin(yaw) * scale, z + np.cos(yaw) * scale], fill=WHITE, width=3)

        for row, (label, active, color) in enumerate(
                [("SPRINT", self.sprinting, SPRINT_BLUE), ("SNEAK", self.sneaking, SNEAK_AMBER),
                 ("JUMP", airborne, WHITE)]):
            top = 8 + row * 24
            draw.rectangle([8, top, 78, top + 18], fill=color if active else PANEL,
                           outline=color, width=2)
            draw.text((14, top + 4), label, fill=PANEL if active else color)
        return np.asarray(image)

    def set_block(self, x, y, z, block):
        super().set_block(x, y, z, block)
        if self.recording:
            self._changes.append((x, y, z, block))

    def _tick(self, *inputs):
        super()._tick(*inputs)
        if self.recording:
            self._capture()


# ------------------------------------------------------------ record episodes

task, env_options = run_options.load(args.run)
if task is None:                                    # older run: the task is in its name
    task = args.run.split("_")[1]
if args.env:
    env_options = json.loads(args.env)
algo = next((cls for name, cls in ALGORITHMS.items() if args.run.startswith(name)), PPO)
model = algo.load(f"runs/{args.run}/model")
env = RecordingEnv(task=task, **env_options)
if model.observation_space.shape != env.observation_space.shape:
    raise SystemExit(
        f"This model expects observations of shape {model.observation_space.shape} but the "
        f"environment gives {env.observation_space.shape}. Pass --env with the options it was trained with, "
        f"e.g. --env '{{}}' for a model trained on the environment's defaults.")

episodes = []           # each: {"blocks": start layout, "frames": [...], "success": bool, "seed": int}
seed = args.first_seed
while len(episodes) < args.episodes and seed < args.first_seed + 50 * args.episodes:
    env.recording = False
    obs, info = env.reset(seed=seed)
    layout = env.blocks.copy()
    env.start_recording()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    if info["is_success"] or args.include_failures:
        episodes.append({"blocks": layout, "frames": env.frames,
                         "success": info["is_success"], "seed": seed})
        print(f"seed {seed}: {'success' if info['is_success'] else 'failure'}, "
              f"{len(env.frames) - 1} ticks ({(len(env.frames) - 1) / 20:.1f} s)")
    seed += 1

if not episodes:
    raise SystemExit("No episodes to export (the policy never succeeded; try --include-failures).")

out = Path("demo") / args.run
out.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------ GIF

images = []
for episode in episodes:
    pictures = [Image.fromarray(frame["image"]) for frame in episode["frames"]]
    images += pictures + [pictures[-1]] * PAUSE_TICKS
images[0].save(out / "demo.gif", save_all=True, append_images=images[1:],
               duration=50, loop=0, optimize=True)        # 50 ms per frame = 20 ticks per second
print(f"wrote {out / 'demo.gif'} ({len(images)} frames)")

# ------------------------------------------------------------------- datapack
# Everything is placed relative to a marker entity that /function replay:start
# drops at your feet. Simulator block (x, y, z) becomes ~x ~y ~z from there.

ORIGIN = "@e[type=minecraft:marker,tag=replay_origin,limit=1]"
AGENT = "@a[tag=replay_agent]"
X, Y, Z = env.size


def build_commands(blocks):
    """Commands that rebuild one episode's starting world at the marker."""
    lines = [
        f"fill ~-1 ~ ~-1 ~{X} ~{Y - 1} ~{Z} air",            # clear the space
        f"fill ~-1 ~-1 ~-1 ~{X} ~ ~{Z} stone",               # base under the floor, and the
    ]                                                        # floor layer with a rim to hold lava
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                block = int(blocks[x, y, z])
                expected = STONE if y == 0 else AIR          # what the fills above left there
                if block != expected:
                    lines.append(f"setblock ~{x} ~{y} ~{z} {BLOCK_NAMES[block]}")
    return lines


functions = {
    "load": [
        "scoreboard objectives add replay_t dummy",
        "execute unless score #t replay_t matches -1.. run scoreboard players set #t replay_t -1",
    ],
    "tick": ["execute if score #t replay_t matches 0.. run function replay:step"],
    "start": [
        "scoreboard objectives add replay_t dummy",
        "kill @e[type=minecraft:marker,tag=replay_origin]",
        "tag @a remove replay_agent",
        "tag @s add replay_agent",
        'execute align xyz run summon minecraft:marker ~ ~ ~ {Tags:["replay_origin"]}',
        "gamemode spectator @s",                             # no gravity or hand in the way
        "scoreboard players set #t replay_t 0",
    ],
    "stop": [
        "scoreboard players set #t replay_t -1",
        f"gamemode creative {AGENT}",
    ],
}

step = []
t = 0
for number, episode in enumerate(episodes):
    functions[f"build_{number}"] = build_commands(episode["blocks"])
    at_origin = f"execute if score #t replay_t matches {t} at {ORIGIN} run"
    step.append(f"{at_origin} function replay:build_{number}")
    step.append(f'{at_origin} title {AGENT} actionbar "Episode {number + 1} of {len(episodes)}"')
    for frame in episode["frames"]:
        at_origin = f"execute if score #t replay_t matches {t} at {ORIGIN} run"
        px, py, pz = frame["pos"]
        step.append(f"{at_origin} tp {AGENT} ~{px:.3f} ~{py:.3f} ~{pz:.3f} "
                    f"{frame['yaw']:.2f} {0.0 if args.level_view else frame['pitch']:.2f}")
        for x, y, z, block in frame["changes"]:
            step.append(f"{at_origin} setblock ~{x} ~{y} ~{z} {BLOCK_NAMES[block]}")
        t += 1
    t += PAUSE_TICKS
step.append("scoreboard players add #t replay_t 1")
step.append(f"execute if score #t replay_t matches {t}.. run function replay:stop")
functions["step"] = step

pack = out / "agent_replay"
if pack.exists():
    shutil.rmtree(pack)
pack.mkdir(parents=True)
(pack / "pack.mcmeta").write_text(json.dumps({
    "pack": {
        "description": f"Replay of {args.run} (simulator run shown in Minecraft)",
        "min_format": 82,
        "max_format": 9999,
    }
}, indent=2))
# Minecraft 1.21 renamed these folders from plural to singular; write both.
for folder in ("function", "functions"):
    target = pack / "data" / "replay" / folder
    target.mkdir(parents=True)
    for name, lines in functions.items():
        (target / f"{name}.mcfunction").write_text("\n".join(lines) + "\n")
    tags = pack / "data" / "minecraft" / "tags" / folder
    tags.mkdir(parents=True)
    (tags / "tick.json").write_text(json.dumps({"values": ["replay:tick"]}))
    (tags / "load.json").write_text(json.dumps({"values": ["replay:load"]}))

print(f"wrote {pack}/ ({len(episodes)} episodes, {t / 20:.0f} s of replay)")
