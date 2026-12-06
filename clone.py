"""Cloning term: nudge the policy toward the keys a demo pressed.

PPO only tries what its own policy gives some chance to. Once the policy has
settled, a point of the demo that needs a key it never presses there cannot be
learned, however close the reward is: the backward curriculum stalled on
exactly that. This adds the missing hint. Between PPO updates it takes a few
gradient steps on a second loss, the behaviour-cloning loss
    -log (chance the policy gives the demo's keys, in the demo's states)
on the points of the demo at and before the curriculum's frontier, and the few
just after it (window). Points further behind the frontier are left to PPO
alone, so there it keeps whatever way of its own it has found. When the
frontier reaches the start of the demo and holds there, the term is switched
off.

The window is there because neighbouring points can look almost alike and
call for different keys: at the setup spot the demo waits one decision, then
goes, and the two states differ only by a small leftover slide. Cloned on the
wait alone, the policy learned to wait in both and stood there until the time
limit. Cloned on both, it has to tell them apart.

The steps are taken right before each round of experience is collected, not in
the same step as PPO's loss. PPO compares the policy after an update with the
policy that collected the data; cloning in between the two would look to it
like a change it has to account for.
"""

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from env import MinecraftEnv


class CloneDemo(BaseCallback):
    """curriculum   the BackwardCurriculum callback, for where the frontier is
    env_options  the training env's options, so the observations match
    steps        gradient steps before each round (PPO itself takes 2,560 per round)
    window       points just after the frontier that are still cloned
    batch, lr    size of each step's batch, and its learning rate
    variants     courses each demo point is seen on (direction, side, height, pad)"""

    def __init__(self, curriculum, env_options, steps=100, window=4, batch=256, lr=3e-4, variants=100):
        super().__init__()
        self.curriculum, self.steps, self.window, self.batch, self.lr = curriculum, steps, window, batch, lr
        env = MinecraftEnv(task="neo3back", **env_options)
        demo = env.task.demo
        obs, actions = [], []
        for point in range(len(demo) - 1):                  # the last state has no keys: the run is over
            env.call_task("set_demo_start", point, 0.0)
            for v in range(variants):
                o, _ = env.reset(seed=1_000_000 + point * variants + v)
                obs.append(o)
                actions.append(demo.action(env, point, env.task.mirrored))
        self.obs = np.array(obs).reshape(len(demo) - 1, variants, -1)
        self.actions = np.array(actions).reshape(len(demo) - 1, variants, -1)
        self.rng = np.random.default_rng(0)

    def _on_training_start(self):
        self.optimizer = torch.optim.Adam(self.model.policy.parameters(), lr=self.lr)

    def _log_prob(self, points):
        """log chance of the demo's keys, on one random course per given point."""
        v = self.rng.integers(self.obs.shape[1], size=len(points))
        obs, _ = self.model.policy.obs_to_tensor(self.obs[points, v])
        actions = torch.as_tensor(self.actions[points, v], device=obs.device)
        _, log_prob, _ = self.model.policy.evaluate_actions(obs, actions)
        return log_prob

    def _on_rollout_start(self):
        frontier = min(self.curriculum.index, len(self.obs) - 1)
        if self.curriculum.done or self.steps == 0:
            return
        last = min(frontier + self.window, len(self.obs) - 1)
        for _ in range(self.steps):
            loss = -self._log_prob(self.rng.integers(0, last + 1, size=self.batch)).mean()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)
            self.optimizer.step()
        with torch.no_grad():
            at_frontier = self._log_prob(np.full(64, frontier)).exp().mean().item()
        self.logger.record("clone/loss", loss.item())
        self.logger.record("clone/frontier_prob", at_frontier)     # chance of the demo's keys at the frontier

    def _on_step(self):
        return True
