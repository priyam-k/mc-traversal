"""How a policy does on natural ground (env/terrain.py): by kind of world, how its episodes end, and by kind of move.

    uv run terrain_eval.py <run> [--task terrain] [--episodes 400]

"fell" is an episode that ended with all health lost to falls. "near" is an episode that ran out of time with the player within 1.5 blocks of the goal and a level of
it: a policy from the courses stops there, because a course ends 1.3 blocks from its diamond.

A move is counted as made when the next cell the player stands on is closer to the goal than the one
it left, and as not made when it is further, or the episode ends there (a fall, a pit, time up).
"""

import argparse
import math
from collections import defaultdict

import numpy as np
import torch
from stable_baselines3 import PPO

import convnet  # noqa: F401  (a run cloned into a grid-filter network needs it to load)
import run_options
from env import MinecraftEnv

parser = argparse.ArgumentParser()
parser.add_argument("run", help="folder name inside runs/")
parser.add_argument("--task", default="terrain", help="terrain, hills, mountain, cliffs or forest")
parser.add_argument("--episodes", type=int, default=400)
parser.add_argument("--first-seed", type=int, default=80_000)
parser.add_argument("--first-world", type=int, default=1_000_000,
                    help="number of the first of the worlds played; training uses the ones from 0")
parser.add_argument("--sight", type=float, default=None, help="furthest a waypoint is placed (default: as the run was trained)")
parser.add_argument("--straight", type=float, default=None, help="how far a route may bend from the line to its waypoint (default: as the run was trained)")
args = parser.parse_args()

torch.set_num_threads(1)
_, options = run_options.load(args.run)
run_options.place_waypoints(args.run, args.sight, args.straight)
policy = PPO.load(f"runs/{args.run}/model", device="cpu")
envs = [MinecraftEnv(task=args.task, task_kwargs={"first": args.first_world}, **options) for _ in range(32)]
seeds = iter(range(args.first_seed, args.first_seed + args.episodes))
obs = np.array([env.reset(seed=next(seeds))[0] for env in envs])
live = [True] * len(envs)
ENDS = ("reached", "near", "time up", "fell", "pit")
lost, seconds = [], []
habits = defaultdict(int)       # decisions with the crouch key held, sprinting, and with the waypoint within 45 degrees of straight ahead
ends, moves, hard = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
while any(live):
    keys = policy.predict(obs, deterministic=True)[0]
    for i, env in enumerate(envs):
        if not live[i]:
            continue
        tx, _, tz = env.target()
        dx, dz, yaw = tx - env.pos[0], tz - env.pos[2], math.radians(env.yaw)
        if math.hypot(dx, dz) >= 0.3:
            habits["aimed"] += 1
            habits["facing"] += (-math.sin(yaw) * dx + math.cos(yaw) * dz) / math.hypot(dx, dz) > math.cos(math.pi / 4)
        obs[i], _, terminated, truncated, info = env.step(keys[i])
        habits["decisions"] += 1
        habits["crouching"] += int(keys[i][4])
        habits["sprinting"] += bool(env.sprinting)
        if terminated or truncated:
            task = env.task
            near = info["distance"] < 1.5 and abs(env.pos[1] - env.goal[1]) <= 1
            end = ("reached" if info["is_success"] else "pit" if info["stranded"] else "fell" if info["dead"]
                   else "near" if near else "time up")
            ends[info["terrain"]][end] += 1
            lost.append(20 - info["health"])
            if info["is_success"]:
                seconds.append(env.steps * env.action_repeat / 20)
            if not info["is_success"]:
                task.moves.setdefault(task.planned(), [0, 0])[1] += 1
            for kind, (made, missed) in task.moves.items():
                moves[kind][0] += made
                moves[kind][1] += missed
            task.moves = {}
            # routes with nothing but walking, stepping and dropping against the rest
            plain = all(kind in ("walk", "step", "drop") for kind in task.route_kinds)
            hard["plain route" if plain else "route with a jump"][0 if info["is_success"] else 1] += 1
            seed = next(seeds, None)
            if seed is None:
                live[i] = False
            else:
                obs[i], _ = env.reset(seed=seed)

print(f"{args.run} on {args.task}, {args.episodes} episodes")
total = defaultdict(int)
for style, counts in sorted(ends.items()):
    n = sum(counts.values())
    for end, c in counts.items():
        total[end] += c
    print(f"  {style:9s} " + "   ".join(f"{end} {counts[end] / n:5.1%}" for end in ENDS) + f"   ({n})")
n = sum(total.values())
print(f"  {'all':9s} " + "   ".join(f"{end} {total[end] / n:5.1%}" for end in ENDS) + f"   ({n})")
for name, (made, missed) in sorted(hard.items()):
    print(f"  {name:18s} reached {made / (made + missed):5.1%}  ({made + missed})")
print(f"  health lost to falls: {np.mean(lost) / 2:.2f} hearts an episode; {np.mean(np.array(lost) > 0):.1%} of episodes lost any")
print(f"  time to the goal when reached: {np.mean(seconds):.1f} s on average")
print(f"  keys, share of decisions: crouching {habits['crouching'] / habits['decisions']:.0%}; sprinting {habits['sprinting'] / habits['decisions']:.0%}; "
      f"facing the waypoint {habits['facing'] / max(habits['aimed'], 1):.0%}")
print("  moves made, by kind:")
for kind, (made, missed) in sorted(moves.items()):
    print(f"    {kind:8s} {made / (made + missed):6.1%}  ({made + missed})")
