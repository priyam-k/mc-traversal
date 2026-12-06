"""Success of a trained policy on the 3-block neo from chosen points of the demo.

    uv run back_points.py <run> 47,41,33,20,0 [episodes]

Every episode starts at exactly that point, and actions are sampled from the
policy, as in training. Shows which stretch of the neo it can and cannot do.
"""
import sys
import numpy as np, torch
from stable_baselines3 import PPO
import run_options
from env import MinecraftEnv
from env.demo import to_local

run = sys.argv[1]
points = [int(x) for x in sys.argv[2].split(",")]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
_, opts = run_options.load(run)
env = MinecraftEnv(task="neo3back", **opts)
model = PPO.load(f"runs/{run}/model", device="cpu")
torch.manual_seed(0)
print(run)
print("start  success  died  timed out  mean decisions  got past the wall")
for k in points:
    env.call_task("set_demo_start", k, 0.0)
    ok = dead = out = steps = past = 0
    for ep in range(n):
        obs, _ = env.reset(seed=50_000 + ep)
        while True:
            a, _ = model.predict(obs, deterministic=False)
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            if term or trunc:
                break
        ok += info["is_success"]; dead += info["dead"]; out += trunc
        past += env.waypoint_index >= 1
    print(f"  {k:2d}    {ok / n:.2f}    {dead / n:.2f}    {out / n:.2f}      {steps / n:6.1f}         {past / n:.2f}")
