"""Give a trained policy the lava channel, without changing how it plays.

    uv run widen.py merged_256_seed0 merged_256_ch_seed0

With lava="channel" (see env/mc_env.py) the observation is the lava-hidden
one followed by a second grid that marks lava. The new policy is the old one
with a weight of zero from every cell of that second grid, in both the
network that picks the keys and the one that estimates value. So on the first
day it does exactly what the old policy does with lava hidden, and training
from there (train.py --init) can give the new cells weight where the reward
calls for it.

It is saved as a run of its own, with its observation recorded, so every
script that takes a run works on it.
"""

import sys

import torch
from stable_baselines3 import PPO

import run_options
from env import MinecraftEnv

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
old_run, new_run = sys.argv[1:]
task, env_options = run_options.load(old_run)
env_options = env_options | {"lava": "channel"}
old = PPO.load(f"runs/{old_run}/model", device="cpu")
env = MinecraftEnv(task=task, **env_options)
new = PPO("MlpPolicy", env, device="cpu", gamma=old.gamma, n_steps=old.n_steps, batch_size=old.batch_size,
          policy_kwargs={"net_arch": old.policy.net_arch})

weights = old.policy.state_dict()
for name, shape in ((name, value.shape) for name, value in new.policy.state_dict().items()):
    have = weights[name]
    if have.shape != shape:                     # a first layer: one column of weights per input
        assert have.shape[0] == shape[0] and have.shape[1] < shape[1], name
        weights[name] = torch.cat([have, torch.zeros(shape[0], shape[1] - have.shape[1])], dim=1)
        print(f"{name}: {tuple(have.shape)} -> {tuple(shape)}, the new columns zero")
new.policy.load_state_dict(weights)
run_options.save(new_run, task, env_options, init=old_run)
new.save(f"runs/{new_run}/model")
print(f"saved runs/{new_run}/model")
