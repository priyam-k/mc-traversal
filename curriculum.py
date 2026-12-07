"""Backward curriculum for tasks that start from a recorded demo (NeoBackTask).

The frontier is the earliest point of the demo that episodes start from.
Training begins with it at the demo's last point, where almost nothing is left
to do. After each round of experience, if enough of the episodes started at
the frontier succeeded, it moves one decision earlier. It never moves forward.

The idea is from Salimans and Chen, "Learning Montezuma's Revenge from a
Single Demonstration" (2018). Two settings differ from a first version that
followed the paper closely and stalled:
  - threshold 50%, not 20%. Moving on at 20% leaves the new point starting
    from a success rate near zero, with nothing to learn from.
  - only half the demo episodes start at the frontier; the rest start from a
    random later point (spread). Started always from the one exact point, the
    policy learned a single narrow line of play and forgot the points behind it.

A third was added after a policy trained this way turned out never to make the
jump on courses at the two lowest heights of the world, and to make it four
times in five everywhere else:
  - the threshold is asked of every group of courses, not of their average.
    The task sorts its courses into groups (for NeoBackTask, by height), and
    the frontier moves only when the worst group passes. Three heights of
    five at 80% average 48% with the other two at nothing: the frontier went
    on, and from then the low courses met the jump only by chance, from
    random later starts, and never learned it.
"""

import csv

from stable_baselines3.common.callbacks import BaseCallback


class BackwardCurriculum(BaseCallback):
    """threshold     share of frontier episodes that must succeed, in every group, before the frontier moves
    spread        share of demo episodes started from a random point after the frontier
    min_episodes  frontier episodes needed before judging
    min_group     and of each group
    start         point to begin at (default: the demo's last)
    log_path      CSV of the frontier and its success after every round"""

    def __init__(self, threshold=0.5, spread=0.5, min_episodes=50, min_group=15, start=None, log_path=None):
        super().__init__()
        self.threshold, self.spread, self.min_episodes, self.min_group = threshold, spread, min_episodes, min_group
        self.start, self.log_path = start, log_path
        self.results = []
        self.index, self.done = 0, False            # done: the frontier is at the demo's start and holding

    def _set(self, index):
        self.index = index
        self.results = []
        self.training_env.env_method("call_task", "set_demo_start", index, self.spread)

    def _on_training_start(self):
        points = max(self.training_env.env_method("call_task", "demo_points"))
        self._set(points - 1 if self.start is None else min(self.start, points - 1))
        if self.log_path:
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "demo_start", "episodes", "success", "worst_group"])

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            # only episodes started at the frontier, and since it last moved
            if done and info.get("demo_start") == self.index:
                self.results.append((info.get("demo_group"), info["is_success"]))
        return True

    def _on_rollout_end(self):
        n = len(self.results)
        rate = sum(made for _, made in self.results) / n if n else 0.0
        groups = {}
        for group, made in self.results:
            groups.setdefault(group, []).append(made)
        worst = min((sum(g) / len(g) for g in groups.values()), default=0.0)
        self.logger.record("curriculum/demo_start", self.index)
        self.logger.record("curriculum/demo_success", rate)
        self.logger.record("curriculum/worst_group", worst)
        if self.log_path:
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, self.index, n, f"{rate:.3f}", f"{worst:.3f}"])
        if n < self.min_episodes or min(len(g) for g in groups.values()) < self.min_group:
            return                                  # keep counting through the next round
        if worst >= self.threshold and self.index > 0:
            self._set(self.index - 1)
        else:
            self.done = self.done or worst >= self.threshold
            self.results = []
