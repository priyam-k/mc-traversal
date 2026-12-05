# eval.py
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import run_options
from env import MinecraftEnv

# cli options for easy experimentation
# > uv run eval.py --task reach --seed 1 --episodes 1000
parser = argparse.ArgumentParser()
parser.add_argument("--task", default="reach")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--name", type=str, default=None)
# experiment options
# the environment options come from the run's saved env.json; these override them
parser.add_argument("--grid-frame", choices=["agent", "world"], default=None,
                    help="block grid turned to face the way the agent faces, or fixed to the world axes")
parser.add_argument("--grid", choices=["front", "full"], default=None,
                    help="see only the blocks in front, or all around")
parser.add_argument("--random", action="store_true",
                    help="baseline: ignore the model and take uniformly random actions")
args = parser.parse_args()

run_name = f"ppo_{args.task}_seed{args.seed}" if args.name is None else args.name

_, env_options = run_options.load(run_name)
if args.grid_frame: env_options["grid_frame"] = args.grid_frame
if args.grid: env_options["grid"] = args.grid
env = MinecraftEnv(task=args.task, **env_options)
if args.random:
    run_name = f"random_{args.task}"
    env.action_space.seed(0)
else:
    model = PPO.load(f"runs/{run_name}/model", device="cpu")
    if model.observation_space.shape != env.observation_space.shape:
        raise SystemExit(f"This model expects observations of shape {model.observation_space.shape} "
                         f"but the environment gives {env.observation_space.shape}.")

n_success = 0
for i in range(args.episodes):
    obs, info = env.reset(seed=(10_000 + i))
    while True:
        if args.random:
            action = env.action_space.sample()
        else:
            action, state = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated: break
    if info["is_success"]:
        n_success += 1
print(f"{run_name}: success ratio {n_success / args.episodes}")