# eval.py
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from env import MinecraftEnv

# cli options for easy experimentation
# > uv run eval.py --task reach --seed 1 --episodes 1000
parser = argparse.ArgumentParser()
parser.add_argument("--task", default="reach")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--name", type=str, default=None)
# experiment options
parser.add_argument("--grid-frame", choices=["agent", "world"], default="agent",
                    help="block grid turned to face the way the agent faces, or fixed to the world axes")
parser.add_argument("--grid", choices=["front", "full"], default="front",
                    help="see only the blocks in front, or all around")
parser.add_argument("--random", action="store_true",
                    help="baseline: ignore the model and take uniformly random actions")
args = parser.parse_args()

run_name = f"ppo_{args.task}_seed{args.seed}" if args.name is None else args.name

env = MinecraftEnv(task=args.task, grid_frame=args.grid_frame, grid=args.grid)
if args.random:
    run_name = f"random_{args.task}"
    env.action_space.seed(0)
else:
    model = PPO.load(f"runs/{run_name}/model", device="cpu")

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