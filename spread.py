"""Worlds spread over several processes, each stepping a share of them (train.py --processes).

One process steps every world in turn, on one core. Here each worker process holds several worlds and
steps them while the others step theirs. The main process still runs the policy once for all of them.
A worker has to hold many worlds for this to pay: handing keys over and getting observations back
costs about as much as stepping a few worlds, so 8 processes with 4 worlds each are barely faster than
one process with 32, while 8 with 32 each are about three times faster.

Every world is seeded by its number, whichever process it is in, so a run comes out the same however
its worlds are spread.
"""

import multiprocessing

import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv


def _worker(pipe, make, count, first, seed, monitor_dir, monitor_kwargs):
    """Hold worlds first .. first+count-1 and do what the main process asks until told to close."""
    envs = make_vec_env(make, n_envs=count, seed=seed, start_index=first, monitor_dir=monitor_dir, monitor_kwargs=monitor_kwargs)
    while True:
        command, *args = pipe.recv()
        if command == "step":
            pipe.send(envs.step(args[0]))
        elif command == "reset":
            pipe.send(envs.reset())
        elif command == "spaces":
            pipe.send((envs.observation_space, envs.action_space))
        elif command == "seed":
            pipe.send(envs.seed(args[0]))
        elif command == "env_method":
            name, method_args, method_kwargs, indices = args
            pipe.send(envs.env_method(name, *method_args, indices=indices, **method_kwargs))
        elif command == "get_attr":
            pipe.send(envs.get_attr(args[0], indices=args[1]))
        elif command == "set_attr":
            pipe.send(envs.set_attr(args[0], args[1], indices=args[2]))
        elif command == "close":
            envs.close()
            pipe.close()
            return


class SpreadVecEnv(VecEnv):
    """make       builds one world; it is sent to the workers, so a functools.partial, not a lambda
    n_envs     worlds in all, shared out evenly
    processes  worker processes"""

    def __init__(self, make, n_envs, processes, seed=None, monitor_dir=None, monitor_kwargs=None):
        self.first = [n_envs * p // processes for p in range(processes + 1)]       # worker p holds first[p] .. first[p+1]-1
        self.pipes, self.workers = [], []
        for p in range(processes):
            mine, theirs = multiprocessing.Pipe()
            worker = multiprocessing.Process(
                target=_worker, daemon=True,
                args=(theirs, make, self.first[p + 1] - self.first[p], self.first[p], seed, monitor_dir, monitor_kwargs))
            worker.start()
            theirs.close()
            self.pipes.append(mine)
            self.workers.append(worker)
        self.pipes[0].send(("spaces",))
        super().__init__(n_envs, *self.pipes[0].recv())

    def _ask(self, messages):
        """Send one message to each worker (None: leave it out) and collect the answers in order."""
        for pipe, message in zip(self.pipes, messages):
            if message is not None:
                pipe.send(message)
        return [pipe.recv() for pipe, message in zip(self.pipes, messages) if message is not None]

    def _shares(self, indices):
        """Which of each worker's own worlds the given world numbers are (None: none of them)."""
        if indices is None:
            return [list(range(b - a)) for a, b in zip(self.first, self.first[1:])]
        wanted = [indices] if isinstance(indices, int) else list(indices)
        shares = [[i - a for i in wanted if a <= i < b] for a, b in zip(self.first, self.first[1:])]
        return [share or None for share in shares]

    def step_async(self, actions):
        for pipe, a, b in zip(self.pipes, self.first, self.first[1:]):
            pipe.send(("step", actions[a:b]))

    def step_wait(self):
        obs, rewards, dones, infos = zip(*[pipe.recv() for pipe in self.pipes])
        return np.concatenate(obs), np.concatenate(rewards), np.concatenate(dones), [i for part in infos for i in part]

    def reset(self):
        return np.concatenate(self._ask([("reset",)] * len(self.pipes)))

    def seed(self, seed=None):
        # a worker numbers its worlds from 0, so it is given the seed its first world should get
        parts = self._ask([("seed", None if seed is None else seed + a) for a in self.first[:-1]])
        return [s for part in parts for s in part]

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        shares = self._shares(indices)
        parts = self._ask([None if s is None else ("env_method", method_name, method_args, method_kwargs, s) for s in shares])
        return [r for part in parts for r in part]

    def get_attr(self, attr_name, indices=None):
        parts = self._ask([None if s is None else ("get_attr", attr_name, s) for s in self._shares(indices)])
        return [r for part in parts for r in part]

    def set_attr(self, attr_name, value, indices=None):
        self._ask([None if s is None else ("set_attr", attr_name, value, s) for s in self._shares(indices)])

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * sum(len(s) for s in self._shares(indices) if s is not None)

    def close(self):
        for pipe in self.pipes:
            pipe.send(("close",))
        for worker in self.workers:
            worker.join()
