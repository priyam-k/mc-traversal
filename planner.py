"""Choosing a route over a sprawl course.

Two parts.

A success model: the chance that the policy, standing on one platform and
sent to another, lands on it. It is fitted to the policy's own attempts, so
it belongs to one policy: what is a safe move for one is a coin toss for
another. It is a logistic regression on yes/no facts about the move (see
describe()): each fact adds its weight to the log-odds of making it.

A route search: among the routes from where the player stands to the diamond,
the one the model gives the best chance of going entirely to plan. A route's
chance is the product of its moves' chances, so the search is a shortest-path
search where a move costs -log(chance): adding the costs multiplies the
chances. The chance of a move depends on how the player arrived (straight on,
or having to turn), so the search is over (platform, direction arrived in)
and not over platforms alone.

The search treats a move that goes wrong as the end. That is nearly true here
(a miss is usually lava), and when the player does land somewhere else the
task asks for a new route from there.
"""

import heapq
import json
import math
from pathlib import Path

import numpy as np

JUMPS = [f"jump {rise:+d}, gap {gap}" for rise in (-1, 0, 1) for gap in (1, 2, 3)]
NEOS = [f"neo, wall {n}" for n in (1, 2, 3)]
JUMP_EXTRAS = ["diagonal", "landing 1 long", "landing 1 wide", "take-off 1 long", "lined up by 1 block"]
ARRIVALS = ["from a standing start", "after a half turn", "after a turn", "back the way it came"]
NAMES = JUMPS + NEOS + JUMP_EXTRAS + ARRIVALS


def describe(task, a, b, came):
    """The move from platform a to platform b as a row of 0s and 1s, one per
    entry of NAMES. came is the direction the player arrived on a in (None if
    it has not moved yet). With every extra at 0 the move is the plain case:
    a roomy landing and take-off, arrived at going the same way."""
    kind, what = task.edges[a][b]
    on = []
    if kind == "neo":
        on.append(f"neo, wall {what}")
    else:
        # a diagonal jump is filed under the straight gap nearest its corner-to-corner distance
        on.append(f"jump {what['rise']:+d}, gap {min(max(round(what['reach']), 1), 3)}")
        if what["overlap"] == 0:
            on.append("diagonal")
        if what["land_along"] == 1:
            on.append("landing 1 long")
        if what["land_across"] == 1:
            on.append("landing 1 wide")
        if what["from_along"] == 1:
            on.append("take-off 1 long")
        if what["overlap"] == 1:
            on.append("lined up by 1 block")
    way = task.heading(a, b)
    if came is None:
        on.append("from a standing start")
    else:
        turn = math.degrees(math.acos(max(-1.0, min(1.0, (way[0] * came[0] + way[1] * came[1])
                                                    / (math.hypot(*way) * math.hypot(*came))))))
        if turn > 100:
            on.append("back the way it came")
        elif turn > 60:
            on.append("after a turn")
        elif turn > 20:
            on.append("after a half turn")
    row = np.zeros(len(NAMES))
    row[[NAMES.index(name) for name in on]] = 1.0
    return row


class SuccessModel:
    """chance(move) = 1 / (1 + exp(-(sum of the weights of the facts that hold)))"""

    def __init__(self, weights, attempts=0):
        self.weights, self.attempts = np.asarray(weights, dtype=np.float64), int(attempts)

    @classmethod
    def fit(cls, rows, made, penalty=1.0):
        """rows: one describe() row per attempt; made: 1 if it landed where it
        was sent. Finds the weights that make the attempts seen most likely
        (lowest log loss), by Newton's method. penalty pulls every weight
        toward 0, which is a chance of one half: a fact seen in few attempts
        is then not trusted far, and a kind of move never missed does not get
        an infinite weight."""
        X, y = np.asarray(rows, dtype=np.float64), np.asarray(made, dtype=np.float64)
        w = np.zeros(X.shape[1])
        for _ in range(50):
            p = 1.0 / (1.0 + np.exp(-X @ w))
            slope = X.T @ (p - y) + penalty * w
            curve = (X * (p * (1 - p))[:, None]).T @ X + penalty * np.eye(len(w))
            step = np.linalg.solve(curve, slope)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        return cls(w, len(y))

    def chance(self, rows):
        return 1.0 / (1.0 + np.exp(-np.asarray(rows) @ self.weights))

    def save(self, path):
        Path(path).write_text(json.dumps({"attempts": self.attempts,
                                          "weights": dict(zip(NAMES, self.weights.tolist()))}, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        saved = json.loads(Path(path).read_text())
        return cls([saved["weights"].get(name, 0.0) for name in NAMES], saved["attempts"])


def log_loss(chance, made):
    """How surprised a forecast was, averaged over attempts: -log of the
    chance it gave to what happened. Lower is better; always saying one half
    scores 0.693."""
    chance, made = np.clip(chance, 1e-6, 1 - 1e-6), np.asarray(made, dtype=np.float64)
    return float(-(made * np.log(chance) + (1 - made) * np.log(1 - chance)).mean())


def _search(task, here, cost):
    """The cheapest route from platform `here` to the diamond's platform,
    where cost(a, b, came) is the price of the move a -> b after arriving on
    a in direction came. Dijkstra's algorithm over (platform, direction
    arrived in). Returns (route, total cost), or (None, inf)."""
    start = (here, task.came if here == task.at else None)
    best, back = {start: 0.0}, {start: None}
    queue, n = [(0.0, 0, start)], 1                # n breaks ties, so that states are never compared
    while queue:
        total, _, state = heapq.heappop(queue)
        if total > best[state]:
            continue
        a, came = state
        if a == task.goal_node:
            route = []
            while state is not None:
                route.append(state[0])
                state = back[state]
            return route[::-1], total
        for b in task.edges[a]:
            after = (b, task.heading(a, b))
            new = total + cost(a, b, came)
            if new < best.get(after, math.inf):
                best[after], back[after] = new, state
                heapq.heappush(queue, (new, n, after))
                n += 1
    return None, math.inf


def fewest(task, here):
    """Router: the route with the fewest moves."""
    return _search(task, here, lambda a, b, came: 1.0)[0]


def safest(model, describe=describe):
    """Router: the route the model gives the best chance of going to plan.
    describe turns a move into the row the model reads (this module's, or
    blockplan.describe for a model that reads the blocks)."""
    def router(task, here):
        return _search(task, here, lambda a, b, came: -math.log(max(float(model.chance(describe(task, a, b, came))), 1e-9)))[0]
    return router


def scattered(task, here):
    """Router: a different route each time (the task's own random routes).
    For gathering attempts at all kinds of move, not for playing well."""
    return task.random_route(task, here)


def once(router):
    """The same router, but asked only at the start: no new route when the
    player lands off the one it was given."""
    return lambda task, here: router(task, here) if here == 0 and task.came is None else None


def route_chance(model, task, route, came=None, describe=describe):
    """The model's chance that every move of a route is made."""
    chance = 1.0
    for a, b in zip(route, route[1:]):
        chance *= float(model.chance(describe(task, a, b, came)))
        came = task.heading(a, b)
    return chance


def run_course(policy, env, seed, deterministic=True, describe=describe):
    """One episode on a sprawl course. Returns (info of the last step, moves,
    first route), where moves has one (describe() row, made) per move the
    player was sent on: made is whether the next platform it stood on was the
    one it was sent to. Dying or running out of time on the way is a miss.
    The walk from the last platform to the diamond is not a move."""
    obs, info = env.reset(seed=seed)
    task = env.task
    first, moves = list(task.route), []
    while True:
        at, came = task.at, task.came
        k = env.waypoint_index + 1
        target = task.route[k] if k < len(task.route) else None
        action, _ = policy.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action)
        over = terminated or truncated
        if (task.at != at or over) and target is not None and target in task.edges[at]:
            moves.append((describe(task, at, target, came), task.at == target))
        if over:
            return info, moves, first
