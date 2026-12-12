"""Each run folder keeps the task and environment options it was trained with
(runs/<run>/env.json), so eval.py, replay.py and pretty can rebuild the same
environment without being told. A policy only makes sense on the observations
it learned from.
"""

import json
from pathlib import Path

# Runs trained before options were saved used train.py's defaults of the time
LEGACY_OPTIONS = {"grid_frame": "agent", "grid": "front"}


def _path(run):
    return Path("runs") / run / "env.json"


def save(run, task, env_options, init=None, waypoints=None, reward=None):
    """init: the run this one started from, if any (kept as a record).
    waypoints: (sight, straight), if the planner placed the run's terrain waypoints other than its usual way.
    reward: costs the run trained with that the environment itself does not have (kept as a record)."""
    path = _path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"task": task, "env": env_options}
    if init:
        saved["init"] = init
    if waypoints:
        saved["waypoints"] = {"sight": waypoints[0], "straight": waypoints[1]}
    if reward:
        saved["reward"] = reward
    path.write_text(json.dumps(saved, indent=2) + "\n")


def load(run):
    """Returns (task, env options). For a run with no saved options the task
    is None and the options are LEGACY_OPTIONS."""
    path = _path(run)
    if not path.exists():
        return None, dict(LEGACY_OPTIONS)
    saved = json.loads(path.read_text())
    return saved["task"], saved["env"]


def place_waypoints(run=None, sight=None, straight=None):
    """Set how the planner places waypoints on terrain (SIGHT and STRAIGHT in env/pathfind.py): as the run
    was trained with, unless given here. Call it before any terrain world is made. Returns (sight, straight)."""
    from env import pathfind
    path = _path(run) if run else None
    kept = json.loads(path.read_text()).get("waypoints", {}) if path and path.exists() else {}
    pathfind.SIGHT = float(sight if sight is not None else kept.get("sight", pathfind.SIGHT))
    pathfind.STRAIGHT = float(straight if straight is not None else kept.get("straight", pathfind.STRAIGHT))
    return pathfind.SIGHT, pathfind.STRAIGHT
