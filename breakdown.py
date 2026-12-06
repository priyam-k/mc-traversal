"""Where a trained policy succeeds and fails on chain-style courses.

    uv run breakdown.py ppo_chain_seed0
    uv run breakdown.py ppo_mix_seed0 --task combo      # test on a task it was not trained on
    uv run breakdown.py ppo_mix_seed0 --retries 20      # and try every failed link again

Prints the share of courses finished, then the success of each link the
policy got to attempt, grouped by what kind of link it was. A link counts as
attempted once the one before it was cleared. The last step, from the last
platform to the diamond, is listed on its own. These numbers are from one run
of each course, always taking the policy's most likely action, with no
second chances.

--retries N then looks at every link the policy died on. It is put back on
the last waypoint it reached, standing still and facing a random way, and
tries that link again: once with its most likely actions, and N times with
actions sampled from the policy (so each try goes differently). That tells a
link it can never make from one it makes some of the time. The course then
carries on from the first try that worked, with most likely actions again,
which gives the share of courses it can finish when it is allowed to retry.
"""

import argparse
import copy
from collections import defaultdict

import torch
from stable_baselines3 import PPO

import run_options
from env import MinecraftEnv

parser = argparse.ArgumentParser()
parser.add_argument("run", help="folder name inside runs/")
parser.add_argument("--task", help="task to test on (default: the one the run was trained on); "
                                   "chain, neos, mix or combo")
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--first-seed", type=int, default=10_000)
parser.add_argument("--retries", type=int, default=0,
                    help="sampled tries at each link the policy dies on, from its last waypoint")
args = parser.parse_args()

saved_task, env_options = run_options.load(args.run)
task_name = args.task or saved_task
env = MinecraftEnv(task=task_name, **env_options)
model = PPO.load(f"runs/{args.run}/model", device="cpu")
RETRY_STEPS = 400 // env.action_repeat      # decisions a retry gets to clear its link: 20 seconds


def link_groups(course, i):
    """The groups the link to waypoint i is counted in. Waypoint i is on
    platform i + 1; the last waypoint is the diamond."""
    pads, kinds = course.pads, course.kinds
    k = i + 1
    if k == len(pads):
        return [("diamond, after a", kinds[-1])]
    a, b = pads[k - 1], pads[k]
    if kinds[k] == "dneo":
        return [("kind", "diagonal neo")]
    if kinds[k] == "neo":
        x0, x1, z0, z1, _ = course.walls[kinds[:k + 1].count("neo") - 1]
        return [("kind", "neo"), ("neo, wall length", str(max(x1 - x0, z1 - z0) + 1))]
    rise = b[4] - a[4]
    gap = max(b[0] - a[1], a[0] - b[1], b[2] - a[3], a[2] - b[3]) - 1
    size = "3x3" if k == len(pads) - 1 else "x".join(map(str, sorted((b[1] - b[0] + 1, b[3] - b[2] + 1))))
    sx, sz = max(b[0] - a[1], a[0] - b[1]) - 1, max(b[2] - a[3], a[2] - b[3]) - 1
    shape = "straight" if min(sx, sz) < 0 else "diagonal"
    if any(link == k for _, link in getattr(course, "stacks", ())):
        shape = "diagonal past a stack"
    return [("kind", "jump"), ("jump, rise and gap", f"{rise:+d}, {gap}"), ("jump, landing", size), ("jump, shape", shape)]


def retry(env, i, deterministic):
    """From a respawn, try to get past waypoint i. True if it did."""
    env.waypoint_index = i                                  # an earlier try may have got past it
    obs = env.respawn()
    for _ in range(RETRY_STEPS):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, _ = env.step(action)
        if env.waypoint_index > i:
            return True
        if terminated or truncated:
            return False
    return False


tries, made = defaultdict(int), defaultdict(int)
courses, finished, finished_retrying = defaultdict(int), defaultdict(int), defaultdict(int)
# Per group of links died on: how many, share of sampled tries made (summed),
# links never / rarely (under a quarter) / mostly (over three quarters) made, links the best-action try made
retried = defaultdict(lambda: [0, 0.0, 0, 0, 0, 0])
timeouts = deaths = 0
for n in range(args.episodes):
    seed = args.first_seed + n
    obs, info = env.reset(seed=seed)
    torch.manual_seed(seed)                                 # the sampled tries are the same every time this is run
    course = getattr(env.task, "current", env.task)         # a mix holds the task it drew
    pads = course.pads
    first = None                                            # how the run without second chances ended
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if not (terminated or truncated):
            continue
        success = info["is_success"]
        if first is None:
            first = (env.waypoint_index, success)
            timeouts += truncated
        if not info["dead"] or not args.retries:
            break

        i = env.waypoint_index                              # the waypoint it died heading for
        deaths += 1
        cleared, best, carry = 0, False, None
        for t in range(args.retries + 1):
            ok = retry(env, i, deterministic=(t == 0))
            if t == 0:
                best = ok
            else:
                cleared += ok
            if ok and carry is None:
                carry = copy.deepcopy(env)                  # where the course goes on from
        for key in link_groups(course, i):
            r = retried[key]
            r[0] += 1
            r[1] += cleared / args.retries
            r[2] += cleared == 0
            r[3] += cleared < args.retries / 4
            r[4] += cleared > 3 * args.retries / 4
            r[5] += best
        if carry is None:
            break                                           # no try got past it
        env = carry
        course = getattr(env.task, "current", env.task)
        if env.task.finished(env):
            success = True
            break
        obs = env._get_obs()

    reached, first_success = first
    has = "with a neo" if "neo" in course.kinds or "dneo" in course.kinds else "jumps only"
    for group in ("all", has):
        courses[group] += 1
        finished[group] += first_success
        finished_retrying[group] += success
    for i in range(min(reached, len(pads) - 1) + 1):        # every link it got to attempt
        keys = link_groups(course, i)
        if i < len(pads) - 1:
            keys.append(("link number", str(i + 1)))
        for key in keys:
            tries[key] += 1
            made[key] += i < reached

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

if args.retries:
    print(f"\nwith retries: {deaths} deaths, each link died on tried again from its last waypoint")
    for group in ("all", "jumps only", "with a neo"):
        if courses[group]:
            print(f"  courses finished, {group:<11} {finished_retrying[group] / courses[group]:.3f}")
    print(f"  the links it died on. made: share of the {args.retries} sampled tries that cleared the link.")
    print("  Then shares of those links: never cleared by a sampled try, rarely (under a quarter of tries),")
    print("  mostly (over three quarters), and best: cleared by the one try with most likely actions")
    group = None
    for key in sorted(retried):
        if key[0] != group:
            group = key[0]
            print(f"  by {group}:")
        links, share, never, rarely, mostly, best = retried[key]
        print(f"    {key[1]:>6}  made {share / links:.2f}  never {never / links:.2f}  rarely {rarely / links:.2f}  "
              f"mostly {mostly / links:.2f}  best {best / links:.2f}  ({links} links)")
