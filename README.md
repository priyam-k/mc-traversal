# mc-traversal

Learned movement for Minecraft: a planner picks waypoints, and a PPO policy does the
parkour between them. A Fabric mod runs the policy in the real game.

## Layout

- `env/` — voxel world with Minecraft Java player physics, plus tasks (layout, shaping, end condition)
- `pretty/` — isometric video renderer for trained policies
- `train.py`, `eval.py` — PPO training and evaluation
- `run_options.py` — saves each run's task and env options to `runs/<run>/env.json`; eval, replay and pretty read them
- `replay.py` — top-down GIF and a datapack that replays a sim episode in Minecraft
- `breakdown.py` — per-link success of a policy on chain-style courses, by kind of jump
- `demos/`, `record_demo.py` — a recorded 3-block neo (the player's state at each decision), and the script that records it
- `curriculum.py` — backward curriculum: episodes start from the end of the demo, then earlier as the policy succeeds
- `planner.py` — route choice on courses with more than one way through: a success model fitted to the policy's own attempts, and a search for the route most likely to go to plan
- `plan_eval.py` — fits that model for a run, then compares ways of choosing the route on the same courses
- `blockplan.py` — the same from the blocks alone: finds the surfaces and the moves on offer in a block array, and prices a move with a small network that reads a height map of the ground around it
- `clone.py` — cloning term: nudges the policy toward the demo's keys at the points the curriculum has not reached yet
- `widen.py` — gives a trained policy the lava channel (`lava="channel"`: lava in a grid of its own) with weights of zero, so it starts out playing exactly as it does with lava hidden
- `anchor.py` — replay anchor (the cloning half of CLEAR): keeps states from the starting policy's play and pulls the policy back toward what it did in them, so PPO does not wear away rare skills
- `warmup.py` — critic warm-up: trains the value estimate alone for a while before PPO may change a policy it did not train
- `spread.py` — worlds spread over several processes, for `train.py --processes`
- `strays.py` — where stray blocks can go on a course without changing how it is played
- `ignore.py` — teaches a policy to ignore strays by cloning: the student plays with them, the teacher answers as if they were not there
- `convnet.py` — a policy network that reads the block grid through 3D filters (`ignore.py --student conv`)
- `clutter.py` — tests a policy on what training never showed it: stray blocks its own path never comes near, solid ground under a course in place of lava, and open ground (flat, single steps, a long ledge, hills)
- `env/terrain.py` — natural ground (hills, a mountainside, terraces, forest) and the task of crossing it to a goal; worlds are numbered, so a policy can be tested on ones it was not trained on
- `env/pathfind.py` — routes over any block world, cell by cell: walking, stepping up, dropping, jumps, and the hops around corners a mountainside needs; gives the waypoints for a route, from wherever the player stands. `plan()` does this from the box of blocks around a player in the game; `Explorer` also remembers every box it has been shown, so a dead end is left for an edge it has not seen yet
- `terrain_eval.py` — how a policy does on natural ground: by kind of world, how its episodes end, and by kind of move
- `env/batch.py` — the simulator for thousands of players at once, as tensors (terrain only so far); `batch_check.py` compares it with `env/mc_env.py`, key for key
- `batch_train.py` — PPO on the batched simulator
- `dagger.py` — merges trained policies into one new network of any size: the student plays, each course's teacher says what it would have done

## Plan

1. Fabric bridge: open-loop trajectory check (sim vs. real game), then closed-loop policy control
2. Procedural course generator and a waypoint-reaching task
3. Planner (A* over standable blocks) feeding waypoints to the policy
4. Vectorized env once training speed is the bottleneck

## Usage

```bash
uv sync
uv run python -m env.test_env
uv run train.py --task chain --seed 0 --steps 1000000
uv run eval.py --task chain --seed 0
uv run -m pretty ppo_chain_seed0 --episodes 3
uv run -m pretty ppo_chain_seed0 --respawn 10          # second chances from the last waypoint
uv run -m pretty ppo_mixstack_fast_seed0 --task scatter --router safest --include-failures   # the planner's route on a scatter course
uv run breakdown.py ppo_chain_seed0 --retries 20      # per-link success, and retries of the links it fails
uv run train.py --task mixback --ticks 2 --turn fine --gamma 0.995 --step-penalty 0.005   # 3-block neos, from the demo backwards
uv run train.py --task neo3back --ticks 2 --turn fine --gamma 0.995 --step-penalty 0.005 --clone-steps 100   # a 3-block neo specialist
uv run train.py --task mixsprawl --init ppo_mix_2t_fine_seed0 --ticks 2 --turn fine --gamma 0.995 --step-penalty 0.005   # diagonals, and sprawl courses on random routes
uv run dagger.py --name merged_256_seed0 --width 256   # one network from a generalist and the neo specialist
uv run widen.py merged_256_seed0 merged_256_ch_seed0   # the same policy with lava in a channel of its own; train on with --init
uv run train.py --task mixall --init merged_256_ch_seed0 --back-start 0 --sharpen 2 --critic-warmup 500000 --lr 1e-4 --target-kl 0.02 --anchor-steps 64 --envs 32 --batch-size 256 --gamma 0.995   # PPO on from a merged policy
uv run plan_eval.py ppo_mix_2t_fine_seed0             # fit a route planner to a policy and test it on sprawl courses
uv run plan_eval.py ppo_mix_2t_fine_seed0 --task scatter   # the same on scatter courses: platforms in every direction, two separate routes or more
uv run plan_eval.py ppo_mixscatter_seed0 --task scatter --model blocks --graph blocks --fit-courses 8000   # plan from the blocks alone
uv run back_points.py ppo_mixback_t50_seed0 47,41,33,20,0   # success on the 3-block neo from points of the demo
```
