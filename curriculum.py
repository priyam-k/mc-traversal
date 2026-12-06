"""Backward curriculum for tasks that start from a recorded demo (NeoBackTask).

Episodes start from one point of the demo. Training begins at the demo's last
point, where almost nothing is left to do. After each round of experience,
if enough of the episodes started from the current point succeeded, the start
moves one decision earlier. It never moves forward again: an episode started
earlier passes through the later points anyway, so they keep being practised.

This is the scheme of Salimans and Chen, "Learning Montezuma's Revenge from a
Single Demonstration" (2018), with their threshold of 20%.
"""

import csv

from stable_baselines3.common.callbacks import BaseCallback


class BackwardCurriculum(BaseCallback):
    """threshold     share of demo episodes that must succeed before the start moves
    min_episodes  demo episodes from the current start needed before judging
    start         point to begin at (default: the demo's last)
    log_path      CSV of the start point and success after every round"""

    def __init__(self, threshold=0.2, min_episodes=50, start=None, log_path=None):
        super().__init__()
        self.threshold, self.min_episodes, self.start, self.log_path = threshold, min_episodes, start, log_path
        self.results = []

    def _set(self, index):
        self.index = index
        self.results = []
        self.training_env.env_method("call_task", "set_demo_start", index)

    def _on_training_start(self):
        points = max(self.training_env.env_method("call_task", "demo_points"))
        self._set(points - 1 if self.start is None else min(self.start, points - 1))
        if self.log_path:
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "demo_start", "episodes", "success"])

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            # episodes begun before the start last moved are not counted
            if done and info.get("demo_start") == self.index:
                self.results.append(info["is_success"])
        return True

    def _on_rollout_end(self):
        n = len(self.results)
        rate = sum(self.results) / n if n else 0.0
        self.logger.record("curriculum/demo_start", self.index)
        self.logger.record("curriculum/demo_success", rate)
        if self.log_path:
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, self.index, n, f"{rate:.3f}"])
        if n < self.min_episodes:
            return                                  # keep counting through the next round
        if rate >= self.threshold and self.index > 0:
            self._set(self.index - 1)
        else:
            self.results = []
