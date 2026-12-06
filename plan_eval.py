"""Fit a route planner to a trained policy, and test whether its routes help.

    uv run plan_eval.py ppo_mix_2t_fine_seed0
    uv run plan_eval.py ppo_mix_2t_fine_seed0 --refit --fit-courses 6000
    uv run plan_eval.py ppo_mix_2t_fine_seed0 --narrow 0.1 --bypass 1.0      # courses with more ways round
    uv run plan_eval.py ppo_mix_2t_fine_seed0 --task scatter                 # platforms scattered, many routes

Step 1, the success model (skipped if runs/<run>/planner.json is there and
--refit is not given). The policy plays sprawl courses on routes picked at
random, so that it attempts every kind of move and not only the ones a good
route would use. Each move it is sent on is one row: what the move was, and
whether it landed where it was sent. The model is fitted to four fifths of
the courses and checked on the rest.

Step 2, the comparison. The same policy plays the same new courses four
times, with only the choice of route changing:
    spine          the route the course was built around, straight jumps and
                   neos only (what a chain course gives it); kept whatever happens.
                   On scatter courses (--task scatter) it is the way the last pad
                   was grown, usually not a short one
    fewest moves   the shortest route; planned again after an off-route landing
    safest, once   the model's safest route, kept whatever happens
    safest         the model's safest route; planned again after an off-route landing
Always with the policy's most likely action, no second chances.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

import planner
import run_options
from env import MinecraftEnv

parser = argparse.ArgumentParser()
parser.add_argument("run", help="folder name inside runs/")
parser.add_argument("--task", default="sprawl", choices=("sprawl", "scatter"), help="the kind of course")
parser.add_argument("--fit-courses", type=int, default=3000, help="courses played to gather attempts for the model")
parser.add_argument("--fit-seed", type=int, default=20_000)
parser.add_argument("--refit", action="store_true", help="gather attempts and fit again, even if a model is saved")
parser.add_argument("--episodes", type=int, default=1000, help="courses in the comparison")
parser.add_argument("--first-seed", type=int, default=10_000)
for knob in ("width", "narrow", "hard", "neo", "bypass"):
    parser.add_argument(f"--{knob}", type=float, help=f"sprawl course setting (default: the task's own)")
args = parser.parse_args()

_, env_options = run_options.load(args.run)
knobs = {k: getattr(args, k) for k in ("width", "narrow", "hard", "neo", "bypass") if getattr(args, k) is not None}
if "width" in knobs:
    knobs["width"] = int(knobs["width"])
env = MinecraftEnv(task=args.task, task_kwargs=knobs, **env_options)
policy = PPO.load(f"runs/{args.run}/model", device="cpu")
saved = Path("runs") / args.run / ("planner.json" if args.task == "sprawl" else f"planner_{args.task}.json")

if args.refit or not saved.exists():
    env.task.router = planner.scattered
    rows, made, course = [], [], []
    for n in range(args.fit_courses):
        _, moves, _ = planner.run_course(policy, env, args.fit_seed + n)
        for row, ok in moves:
            rows.append(row)
            made.append(ok)
            course.append(n)
    rows, made, course = np.array(rows), np.array(made, dtype=float), np.array(course)
    seen, held = course < args.fit_courses * 4 // 5, course >= args.fit_courses * 4 // 5
    model = planner.SuccessModel.fit(rows[seen], made[seen])
    model.save(saved)

    print(f"success model for {args.run}: {int(seen.sum())} moves from {args.fit_courses * 4 // 5} courses on random routes")
    print("  each fact about a move, how often it was seen, its weight, and the chance that weight alone gives")
    print("  (a move's chance comes from adding the weights of everything true of it)")
    for name, weight, count in zip(planner.NAMES, model.weights, rows[seen].sum(0)):
        if count:
            alone = f"{1 / (1 + math.exp(-weight)):.2f}" if name in planner.JUMPS + planner.NEOS else "    "
            print(f"    {name:>22}  {int(count):5d}  {weight:+.2f}  {alone}")

    # Checked on courses it was not fitted to. Three forecasts: the same
    # chance for every move, a chance per kind (jump or neo), and the model.
    chance = model.chance(rows[held])
    is_neo = rows[:, [planner.NAMES.index(n) for n in planner.NEOS]].sum(1) > 0
    by_kind = np.where(is_neo[held], made[seen & is_neo].mean(), made[seen & ~is_neo].mean())
    print(f"  on {int(held.sum())} moves from the other courses, log loss (lower is better):")
    print(f"    one chance for every move  {planner.log_loss(np.full(held.sum(), made[seen].mean()), made[held]):.3f}")
    print(f"    one chance per kind        {planner.log_loss(by_kind, made[held]):.3f}")
    print(f"    the model                  {planner.log_loss(chance, made[held]):.3f}")
    print("  the model's chance against what happened, on those moves:")
    for low in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9):
        high = {0.8: 0.9, 0.9: 1.01}.get(low, low + 0.2)
        inside = (chance >= low) & (chance < high)
        if inside.sum():
            print(f"    said {low:.1f} to {min(high, 1.0):.1f}: mean {chance[inside].mean():.2f}, made {made[held][inside].mean():.2f}  "
                  f"({int(inside.sum())} moves)")
    print()
else:
    model = planner.SuccessModel.load(saved)
    print(f"success model for {args.run}: loaded from {saved} ({model.attempts} moves)\n")

routers = {
    "spine": None,
    "fewest moves": planner.fewest,
    "safest, once": planner.once(planner.safest(model)),
    "safest": planner.safest(model),
}
GROUPS = ("all", "no neo on the spine", "neo on the spine, a way round", "neo on the spine, no way round")
no_neo = lambda a, b, came: math.inf if env.task.edges[a][b][0] == "neo" else 1.0      # for "is there a way round"

won = {name: np.zeros(args.episodes, dtype=bool) for name in routers}
group = [None] * args.episodes
chance = {name: np.zeros(args.episodes) for name in routers}      # the model's chance for the route first given
stats = {name: {"moves": 0, "neo": 0, "differs": 0, "timeouts": 0} for name in routers}
for name, router in routers.items():
    env.task.router = router
    for n in range(args.episodes):
        info, _, first = planner.run_course(policy, env, args.first_seed + n)
        task = env.task
        won[name][n] = info["is_success"]
        kinds = [task.edges[a][b][0] for a, b in zip(first, first[1:])]
        s = stats[name]
        s["moves"] += len(kinds)
        s["neo"] += "neo" in kinds
        chance[name][n] = planner.route_chance(model, task, first)
        s["differs"] += first != task.spine
        s["timeouts"] += (not info["is_success"]) and (not info["dead"])
        if name == "spine":
            if "neo" not in kinds:
                group[n] = GROUPS[1]
            else:
                # task.at has moved during the episode; ask from the start pad with no arrival direction
                task.at, task.came = 0, None
                group[n] = GROUPS[2] if planner._search(task, 0, no_neo)[0] else GROUPS[3]
group = np.array(group)

N = args.episodes
print(f"{args.run} on {args.task}{' ' + str(knobs) if knobs else ''}, {N} courses")
print("  courses finished, by how the route was chosen:")
print(f"    {'':>13}  " + "  ".join(f"{g:>30}" for g in GROUPS))
print(f"    {'courses':>13}  " + "  ".join(f"{int((group == g).sum()) if g != 'all' else N:>30}" for g in GROUPS))
for name in routers:
    cells = [won[name].mean()] + [won[name][group == g].mean() if (group == g).any() else float("nan") for g in GROUPS[1:]]
    print(f"    {name:>13}  " + "  ".join(f"{c:>30.3f}" for c in cells))
print("  the routes first given (moves, share with a neo, share that are not the spine, the model's chance")
print("  that the whole route goes to plan) and the courses that ran out of time:")
for name in routers:
    s = stats[name]
    print(f"    {name:>13}  {s['moves'] / N:.2f} moves  neo {s['neo'] / N:.2f}  not the spine {s['differs'] / N:.2f}  "
          f"model's chance {chance[name].mean():.2f}  timed out {s['timeouts']}")
print("  course by course against the spine (finished where the spine did not / the other way round):")
for name in list(routers)[1:]:
    gained, lost = int((won[name] & ~won["spine"]).sum()), int((~won[name] & won["spine"]).sum())
    print(f"    {name:>13}  +{gained} / -{lost}")

# The test of the planner itself: the courses where the model says its route is
# clearly safer than the spine. Elsewhere the two routes are the same or as good
# as each other, and no way of choosing could show a difference.
gain = chance["safest"] - chance["spine"]
for least in (0.05, 0.15):
    better = gain >= least
    if better.any():
        print(f"  the {int(better.sum())} courses where the model puts its route at least {least:.2f} above the spine:")
        for name in ("spine", "safest, once", "safest"):
            print(f"    {name:>13}  model's chance {chance[name][better].mean():.2f}  finished {won[name][better].mean():.3f}")
