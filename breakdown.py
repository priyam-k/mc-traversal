"""Where a trained policy succeeds and fails on chain-style courses.

    uv run breakdown.py ppo_chain_seed0
    uv run breakdown.py ppo_mix_seed0 --task combo      # test on a task it was not trained on

Prints the share of courses finished, then the success of each link the
policy got to attempt, grouped by what kind of link it was. A link counts as
attempted once the one before it was cleared. The last step, from the last
platform to the diamond, is listed on its own.
"""

import argparse
from collections import defaultdict

from stable_baselines3 import PPO

import run_options
from env import MinecraftEnv

parser = argparse.ArgumentParser()
parser.add_argument("run", help="folder name inside runs/")
parser.add_argument("--task", help="task to test on (default: the one the run was trained on); "
                                   "chain, neos, mix or combo")
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--first-seed", type=int, default=10_000)
args = parser.parse_args()

saved_task, env_options = run_options.load(args.run)
task_name = args.task or saved_task
env = MinecraftEnv(task=task_name, **env_options)
model = PPO.load(f"runs/{args.run}/model", device="cpu")

tries, made = defaultdict(int), defaultdict(int)
courses, finished = defaultdict(int), defaultdict(int)
timeouts = 0
for i in range(args.episodes):
    obs, info = env.reset(seed=args.first_seed + i)
    course = getattr(env.task, "current", env.task)         # a mix holds the task it drew
    pads, kinds, walls = course.pads, course.kinds, iter(course.walls)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    timeouts += truncated
    has = "with a neo" if "neo" in kinds else "jumps only"
    for group in ("all", has):
        courses[group] += 1
        finished[group] += info["is_success"]

    reached = env.waypoint_index                            # links cleared
    for k in range(1, len(pads)):
        a, b = pads[k - 1], pads[k]
        if kinds[k] == "neo":
            x0, x1, z0, z1, _ = next(walls)
            keys = [("kind", "neo"), ("neo, wall length", str(max(x1 - x0, z1 - z0) + 1))]
        else:
            rise = b[4] - a[4]
            gap = max(b[0] - a[1], a[0] - b[1], b[2] - a[3], a[2] - b[3]) - 1
            size = "3x3" if k == len(pads) - 1 else "x".join(map(str, sorted((b[1] - b[0] + 1, b[3] - b[2] + 1))))
            keys = [("kind", "jump"), ("jump, rise and gap", f"{rise:+d}, {gap}"), ("jump, landing", size)]
        if k > reached + 1:
            break                                           # never got this far
        for key in keys + [("link number", str(k))]:
            tries[key] += 1
            made[key] += k <= reached
    if reached >= len(pads) - 1:                            # on the last platform: the diamond is left
        key = ("diamond, after a", kinds[-1])
        tries[key] += 1
        made[key] += info["is_success"]

print(f"{args.run} on {task_name}, {args.episodes} courses ({timeouts} timed out)")
for group in ("all", "jumps only", "with a neo"):
    if courses[group]:
        print(f"  courses finished, {group:<11} {finished[group] / courses[group]:.3f}  ({courses[group]} courses)")
group = None
for key in sorted(tries):
    if key[0] != group:
        group = key[0]
        print(f"  by {group}:")
    print(f"    {key[1]:>6}  {made[key] / tries[key]:.2f}  ({tries[key]} attempts)")
