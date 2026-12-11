"""Replay anchor: keep a policy from forgetting what it could do when training began.

PPO learns only from the round of play it has just gathered. A skill that
takes up little of that play and has to be exact, like the 3-block neo on the
lowest courses (about 1 episode in 20 of the training mix), gets few and noisy
updates of its own while every other update moves the same weights. It
drifts, and once it fails its reward is gone and it does not come back.

This is the cloning half of CLEAR (Rolnick et al., "Experience Replay for
Continual Learning", 2019). Before training, the starting policy plays the
training courses and the states it passes through are kept (the buffer),
each with the chance the starting policy gives every key there. Then, before
each round of PPO, a few gradient steps are taken on
    KL(starting policy's chances || the policy's chances now)
over states drawn from the buffer: zero where the policy still does what it
did, and a pull back where it has moved. PPO still changes the policy
wherever the reward says to; the anchor makes it pay for changes, so the
ones that survive are the ones the reward keeps asking for.

Three things are not as in CLEAR:
  - no reward is learned from the buffer. CLEAR's learner can use old play
    as experience; PPO cannot without a correction, and only the cloning
    term is used here.
  - the value estimate is not cloned. A policy that PPO did not train starts
    with a poor critic (see warmup.py), and that is not worth holding on to.
  - the buffer is filled once, by the starting policy. CLEAR keeps adding new
    play with the outputs of the day, so its anchor follows the policy as it
    improves. A fixed one holds the policy to where it began for good, which
    is right for protecting skills and a brake on improving them.

States are drawn evenly over groups of courses (the kind of course, and
whether it is at height 0, 1 or higher: the heights the lava channel can tell
apart), not evenly over states, so a rare group is anchored as firmly as a
common one. As with clone.py, the steps are taken between rounds and not
inside PPO's own loss: PPO compares the policy after its update with the one
that gathered the round.
"""

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from env import MinecraftEnv


def course_group(env):
    """Which group the course just built belongs to: which task of a mix (and
    of a mix inside it), and its height, 0, 1 or 2 and above."""
    task, kind = env.task, []
    while hasattr(task, "current"):
        kind.append(task.tasks.index(task.current))
        task = task.current
    y = task.pads[0][4] if hasattr(task, "pads") else task.nodes[0][4] if hasattr(task, "nodes") else 0
    return (*kind, min(int(y), 2))


class ReplayAnchor(BaseCallback):
    """task, env_options  the training courses and observation
    steps        gradient steps before each round (PPO at batch 256 takes 640 a round)
    states       size of the buffer
    back         (start, spread) for courses that begin from a recorded demo, as in training
    batch, lr    size of each step's batch, and its learning rate"""

    def __init__(self, task, env_options, steps=64, states=100_000, back=None, batch=512, lr=1e-4, envs=32, seed=0):
        super().__init__()
        self.task, self.env_options, self.steps, self.states, self.back = task, env_options, steps, states, back
        self.batch, self.lr, self.envs, self.rng = batch, lr, envs, np.random.default_rng(seed)

    def _logits(self, obs):
        policy = self.model.policy
        return policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(obs)))

    def _on_training_start(self):
        # The starting policy plays, drawing its keys as training does, and every state is kept
        envs = [MinecraftEnv(task=self.task, **self.env_options) for _ in range(self.envs)]
        if self.back is not None:
            for env in envs:
                env.call_task("set_demo_start", *self.back)
        obs = np.array([env.reset(seed=int(self.rng.integers(2**31)))[0] for env in envs])
        group = [course_group(env) for env in envs]
        seen, groups = [], []
        while len(seen) * len(envs) < self.states:
            seen.append(obs.astype(np.float16))
            groups.extend(group)
            actions, _ = self.model.policy.predict(obs, deterministic=False)
            obs = obs.copy()
            for i, env in enumerate(envs):
                obs[i], _, terminated, truncated, _ = env.step(actions[i])
                if terminated or truncated:
                    obs[i], _ = env.reset(seed=int(self.rng.integers(2**31)))
                    group[i] = course_group(env)
        self.obs = torch.as_tensor(np.concatenate(seen).astype(np.float32), device=self.model.device)
        with torch.no_grad():
            self.wanted = self._logits(self.obs)
        names = sorted(set(groups))
        self.rows = [np.flatnonzero([g == name for g in groups]) for name in names]
        self.splits = list(np.cumsum(self.model.action_space.nvec)[:-1])
        self.optimizer = torch.optim.Adam(self.model.policy.parameters(), lr=self.lr)
        print(f"anchor: {len(self.obs):,} states of the starting policy in {len(names)} groups of courses, "
              f"the smallest {min(len(r) for r in self.rows):,} states", flush=True)

    def _apart(self, rows):
        """KL from the starting policy's chances to the policy's now, summed over the key groups."""
        logits, total = self._logits(self.obs[rows]), 0.0
        for mine, theirs in zip(torch.tensor_split(logits, self.splits, dim=1),
                                torch.tensor_split(self.wanted[rows], self.splits, dim=1)):
            theirs = torch.log_softmax(theirs, dim=1)
            total = total + (theirs.exp() * (theirs - torch.log_softmax(mine, dim=1))).sum(dim=1).mean()
        return total

    def _draw(self):
        which = self.rng.integers(len(self.rows), size=self.batch)
        return np.array([self.rows[g][self.rng.integers(len(self.rows[g]))] for g in which])

    def _on_rollout_start(self):
        for step in range(self.steps):
            loss = self._apart(self._draw())
            if step == 0:
                self.logger.record("anchor/kl_before", loss.item())    # how far the last round of PPO left it
            if not loss.requires_grad:              # the policy is frozen (critic warm-up): nothing has moved
                break
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)
            self.optimizer.step()
        if self.steps:
            self.logger.record("anchor/kl_after", loss.item())

    def _on_step(self):
        return True
