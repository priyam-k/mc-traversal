# mc-traversal

Learned movement for Minecraft: a planner picks waypoints, and a PPO policy does the
parkour between them. A Fabric mod runs the policy in the real game.

## Layout

- `env/` — voxel world with Minecraft Java player physics, plus tasks (layout, shaping, end condition)
- `pretty/` — isometric video renderer for trained policies
- `train.py`, `eval.py` — PPO training and evaluation
- `run_options.py` — saves each run's task and env options to `runs/<run>/env.json`; eval, replay and pretty read them
- `replay.py` — top-down GIF and a datapack that replays a sim episode in Minecraft

## Plan

1. Fabric bridge: open-loop trajectory check (sim vs. real game), then closed-loop policy control
2. Procedural course generator and a waypoint-reaching task
3. Planner (A* over standable blocks) feeding waypoints to the policy
4. Vectorized env once training speed is the bottleneck

## Usage

```bash
uv sync
uv run python -m env.test_env
uv run train.py --task climb --seed 0 --steps 3000000
uv run eval.py --task climb --seed 0
uv run -m pretty ppo_climb_seed0 --episodes 3
```
