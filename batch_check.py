"""Does env/batch.py move a player as MinecraftEnv does?

Plays a saved policy in ordinary environments, with some decisions swapped
for random keys so it also ends up in places the policy would not go. Every
key press is given to the batched players too, tick for tick, and after each
decision the two are compared: position, speed, facing, and every flag the
next tick depends on. Where they differ the batched player is set back to the
environment's state and the difference counted.

> uv run batch_check.py <run> [--worlds 64] [--decisions 2000] [--random 0.15] [--device cpu]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from env import MinecraftEnv
from env.batch import BatchPlayers
from env.mc_env import FORWARD_KEYS, STRAFE_KEYS

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--task", default=None, help="courses to play (default: the run's own)")
parser.add_argument("--worlds", type=int, default=64)
parser.add_argument("--decisions", type=int, default=2000)
parser.add_argument("--random", type=float, default=0.15, help="share of decisions made with random keys")
parser.add_argument("--device", default="cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

saved = json.loads(Path(f"runs/{args.run}/env.json").read_text())
policy = PPO.load(f"runs/{args.run}/model", device="cpu")
envs = [MinecraftEnv(task=args.task or saved["task"], **saved["env"]) for _ in range(args.worlds)]
rng = np.random.default_rng(args.seed)
N, repeat, bins = args.worlds, envs[0].action_repeat, np.array(envs[0].turn_bins)

players = BatchPlayers(N, (40, 48, 40), N, device=args.device)
players.world[:] = torch.arange(N)
kinds = {"pos": float, "vel": float, "yaw": float, "pitch": float, "fall_distance": float, "height": float}


def place(i, env):
    """Give batched player i the environment's world and state."""
    players.set_world(i, env.blocks)
    for name in players.FIELDS:
        value = 0 if name == "hurt" else getattr(env, name)
        getattr(players, name)[i] = torch.as_tensor(value, dtype=getattr(players, name).dtype)


obs = np.array([env.reset(seed=int(rng.integers(2**31)))[0] for env in envs])
for i, env in enumerate(envs):
    place(i, env)

compared = apart = episodes = deaths = missed = alone = 0
worst, examples = 0.0, []
for decision in range(args.decisions):
    actions, _ = policy.predict(obs, deterministic=False)
    swap = rng.random(N) < args.random
    actions[swap] = [envs[0].action_space.sample() for _ in range(int(swap.sum()))] if swap.any() else actions[swap]
    actions[:, 5:7] = 0                                       # no clicks: the batched players have none yet
    ended, stranded = np.zeros(N, dtype=bool), np.zeros(N, dtype=bool)
    for i, env in enumerate(envs):
        obs[i], _, terminated, truncated, info = env.step(actions[i])
        ended[i], stranded[i] = terminated or truncated, bool(info.get("stranded"))

    tensor = lambda values, kind: torch.as_tensor(np.asarray(values), dtype=kind, device=players.device)
    keys = (tensor(bins[actions[:, 7]], players.dtype), tensor(bins[actions[:, 8]], players.dtype),
            tensor(np.array(FORWARD_KEYS)[actions[:, 0]], players.dtype), tensor(np.array(STRAFE_KEYS)[actions[:, 1]], players.dtype),
            tensor(actions[:, 2] > 0, torch.bool), tensor(actions[:, 3] > 0, torch.bool), tensor(actions[:, 4] > 0, torch.bool))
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
for line in examples:
    print("  " + line)
