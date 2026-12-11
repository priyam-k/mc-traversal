"""Does env/batch.py move a player as MinecraftEnv does?

Plays a saved policy in ordinary environments, with some decisions swapped
for random keys so it also ends up in places the policy would not go. Every
key press is given to the batched players too, tick for tick, and after each
decision the two are compared: position, speed, facing, and every flag the
next tick depends on. Where they differ the batched player is set back to the
environment's state and the difference counted.

With --whole (terrain only) the batched side is BatchTerrain, and what is
compared after each decision is everything the learner gets: the observation,
the reward, and whether and how the episode ended.

> uv run batch_check.py <run> [--worlds 64] [--decisions 2000] [--random 0.15] [--device cpu]
> uv run batch_check.py <run> --task terrain --whole
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from env import MinecraftEnv
from env.batch import BatchPlayers, BatchTerrain
from env.mc_env import FORWARD_KEYS, STRAFE_KEYS

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--task", default=None, help="courses to play (default: the run's own)")
parser.add_argument("--worlds", type=int, default=64)
parser.add_argument("--decisions", type=int, default=2000)
parser.add_argument("--random", type=float, default=0.15, help="share of decisions made with random keys")
parser.add_argument("--device", default="cpu")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--whole", action="store_true", help="compare observations, rewards and endings too (needs --task terrain)")
args = parser.parse_args()

saved = json.loads(Path(f"runs/{args.run}/env.json").read_text())
policy = PPO.load(f"runs/{args.run}/model", device="cpu")
envs = [MinecraftEnv(task=args.task or saved["task"], **saved["env"]) for _ in range(args.worlds)]
rng = np.random.default_rng(args.seed)
N, repeat, bins = args.worlds, envs[0].action_repeat, np.array(envs[0].turn_bins)

if args.whole:
    batch = BatchTerrain(N, N, N, device=args.device, action_repeat=repeat, max_steps=envs[0].max_steps, turn_bins=envs[0].turn_bins,
                         gamma=envs[0].gamma, step_penalty=envs[0].step_penalty, reach=envs[0].task.reach)
    players = batch.players
else:
    players = BatchPlayers(N, (40, 48, 40), N, device=args.device)
players.world[:] = torch.arange(N)
kinds = {"pos": float, "vel": float, "yaw": float, "pitch": float, "fall_distance": float, "height": float}


def place(i, env):
    """Give batched player i the environment's world and state."""
    if args.whole:
        task = env.task
        batch.set_world(i, env.blocks, task.ground)
        batch.set_route(i, i, task.routes)
        batch.route[i], batch.at[i], batch.steps[i] = i, task.at, env.steps
        batch.done[i], batch.stranded[i] = task.done, task.stranded
        batch.goal[i] = torch.as_tensor(env.goal, dtype=batch.dtype)
        batch.base[i], batch.phi[i] = task._base, env._phi
    else:
        players.set_world(i, env.blocks)
    for name in players.FIELDS:
        value = 0 if name == "hurt" else getattr(env, name)
        getattr(players, name)[i] = torch.as_tensor(value, dtype=getattr(players, name).dtype)


obs = np.array([env.reset(seed=int(rng.integers(2**31)))[0] for env in envs])
for i, env in enumerate(envs):
    place(i, env)

if args.whole:
    first = batch.observation().cpu().numpy()
    print(f"observations at the start: largest difference {np.abs(first - obs).max():.3g}")
compared = apart = episodes = deaths = missed = alone = 0
seen = {"observation": 0.0, "reward": 0.0, "ending": 0}
worst, examples = 0.0, []
for decision in range(args.decisions):
    actions, _ = policy.predict(obs, deterministic=False)
    swap = rng.random(N) < args.random
    actions[swap] = [envs[0].action_space.sample() for _ in range(int(swap.sum()))] if swap.any() else actions[swap]
    actions[:, 5:7] = 0                                       # no clicks: the batched players have none yet
    ended, stranded = np.zeros(N, dtype=bool), np.zeros(N, dtype=bool)
    rewards, endings = np.zeros(N), np.zeros((N, 3), dtype=bool)
    for i, env in enumerate(envs):
        obs[i], rewards[i], terminated, truncated, info = env.step(actions[i])
        ended[i], stranded[i] = terminated or truncated, bool(info.get("stranded"))
        endings[i] = terminated, truncated, info["is_success"]

    tensor = lambda values, kind: torch.as_tensor(np.asarray(values), dtype=kind, device=players.device)
    keys = (tensor(bins[actions[:, 7]], players.dtype), tensor(bins[actions[:, 8]], players.dtype),
            tensor(np.array(FORWARD_KEYS)[actions[:, 0]], players.dtype), tensor(np.array(STRAFE_KEYS)[actions[:, 1]], players.dtype),
            tensor(actions[:, 2] > 0, torch.bool), tensor(actions[:, 3] > 0, torch.bool), tensor(actions[:, 4] > 0, torch.bool))
    if args.whole:
        got = [x.cpu().numpy() for x in batch.step(tensor(actions, torch.long), reset=False)]
        wrong = (np.stack(got[2:], axis=1) != endings).any(axis=1)
        gap_obs, gap_reward = np.abs(got[0] - obs).max(axis=1), np.abs(got[1] - rewards)
        seen["ending"] += int(wrong.sum())
        seen["observation"], seen["reward"] = max(seen["observation"], gap_obs.max()), max(seen["reward"], gap_reward.max())
        for i in np.flatnonzero(wrong | (gap_obs > 1e-5) | (gap_reward > 1e-9))[:max(0, 8 - len(examples))]:
            examples.append(f"decision {decision}, world {i}: observation {gap_obs[i]:.3g} apart (entry {np.abs(got[0][i] - obs[i]).argmax()}), "
                            f"reward {rewards[i]:.6f} against {got[1][i]:.6f}, ending {endings[i].tolist()} against {[bool(g[i]) for g in got[2:]]}")
    else:
        players.hurt.zero_()
        for _ in range(repeat):
            players.tick(*keys)

    state = {name: getattr(players, name).cpu().numpy() for name in players.FIELDS}
    for i, env in enumerate(envs):
        if ended[i]:
            # The environment stops a decision early when the episode ends, so only the deaths are compared
            episodes += 1
            if env.dead and not stranded[i]:
                deaths += 1
                alone += not state["dead"][i]       # may be the task's doing: some end an episode as a death themselves
            if state["dead"][i] and not env.dead:
                missed += 1
                examples.append(f"decision {decision}, world {i}: the batched player died and the environment's did not")
            obs[i], _ = env.reset(seed=int(rng.integers(2**31)))
            place(i, env)
            continue
        compared += 1
        gap = max(float(np.max(np.abs(state[name][i] - np.asarray(getattr(env, name), dtype=float)))) for name in kinds)
        flags = [name for name in players.FIELDS if name not in kinds and state[name][i] != getattr(env, name)]
        worst = max(worst, gap if gap < 1e-6 else 0.0)
        if gap > 1e-9 or flags:
            apart += 1
            if len(examples) < 8:
                examples.append(f"decision {decision}, world {i}: numbers {gap:.3g} apart, flags that differ {flags}; "
                                f"env pos {env.pos} vel {env.vel}, batched pos {state['pos'][i].tolist()} vel {state['vel'][i].tolist()}")
            place(i, env)

print(f"{compared:,} decisions compared ({compared * repeat:,} ticks) over {episodes:,} episodes, {deaths:,} of them ending in a death")
print(f"apart after a decision: {apart:,} ({apart / max(compared, 1):.4%}); the batched player died alone: {missed}; the environment's did: {alone}")
print(f"largest difference among the rest: {worst:.3g}")
if args.whole:
    print(f"largest difference in an observation {seen['observation']:.3g}, in a reward {seen['reward']:.3g}; endings that differ: {seen['ending']}")
for line in examples:
    print("  " + line)
