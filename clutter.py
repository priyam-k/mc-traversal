"""How much do blocks that cannot matter change what a policy does?

    uv run clutter.py <run> <task> strays <courses> <K>
    uv run clutter.py <run> <task> ground <courses>
    uv run clutter.py <run> <task> field <courses> flat|step|terrace|hills      (the task is not used)

strays K   Play each course clean and keep every position the player passed through. Then put K stone
           blocks in air cells within 4 blocks of that path but never within 1 block of the player's
           body at any tick, and play it again. The clean key presses still finish the course in the
           cluttered world (checked every time), so only what the policy sees has changed.
ground     Raise solid ground everywhere up to the lowest platform of the course, in place of the lava.
           Courses are grouped by how far their highest platform is above the ground.
field KIND Not a course from training: solid ground two blocks deep, three waypoints 3 to 7 blocks apart
           in any direction, then a diamond. flat: the waypoints are spots on the ground. step: each is on
           top of a single block standing on the ground, and the diamond is on a 3x3 slab one block high.
           terrace: as flat, with the ground one block higher past a line across the world. hills: as
           flat, on rolling ground of three levels.
"""
import sys, math
from collections import defaultdict
import numpy as np
from stable_baselines3 import PPO
import run_options
from env import MinecraftEnv, AIR, LAVA, STONE, DIAMOND
from env.tasks import ChainTask


class FieldTask(ChainTask):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def build(self, env, rng):
        X, _, Z = env.size
        xs, zs = np.meshgrid(np.arange(X), np.arange(Z), indexing="ij")
        H = np.ones((X, Z), int)                             # top layer of the ground in each column
        if self.kind == "terrace":                           # one long ledge: the ground is a block higher past a line
            line = int(rng.integers(13, 19))
            H += ((xs if rng.random() < 0.5 else zs) >= line) ^ (rng.random() < 0.5)
        elif self.kind == "hills":                           # rolling ground, three levels, steps of one block
            waves = sum(np.sin(xs * rng.uniform(0.15, 0.4) * math.cos(t) + zs * rng.uniform(0.15, 0.4) * math.sin(t) + rng.uniform(0, 6.3))
                        for t in rng.uniform(0, math.pi, 3))
            H += np.clip(np.round(waves / 1.5 + 1), 0, 2).astype(int)
        for x in range(X):
            for z in range(Z):
                env.fill(x, x + 1, 0, H[x, z] + 1, z, z + 1, STONE)
        while True:
            x, z = int(rng.integers(8, X - 8)), int(rng.integers(8, Z - 8))
            spots = [(x, z)]
            for _ in range(200):
                angle, far = rng.uniform(0, 2 * math.pi), rng.uniform(3, 7)
                nx, nz = int(spots[-1][0] + far * math.cos(angle)), int(spots[-1][1] + far * math.sin(angle))
                if 8 <= nx < X - 8 and 8 <= nz < Z - 8 and all(max(abs(nx - a), abs(nz - b)) >= 3 for a, b in spots):
                    spots.append((nx, nz))
                if len(spots) == 5:
                    break
            if len(spots) == 5 and (self.kind in ("flat", "step") or len({H[a, b] for a, b in spots}) > 1):
                break
        env.pos, env.yaw = [x + 0.5, H[x, z] + 1.0, z + 0.5], float(rng.uniform(-180, 180))
        up = 1 if self.kind == "step" else 0
        self._targets = [(a, a, b, b, int(H[a, b]) + up) for a, b in spots[1:4]]
        gx, gz = spots[4]
        g = int(H[gx, gz])
        if up:
            for a, a1, b, b1, y in self._targets:
                env.fill(a, a + 1, y, y + 1, b, b + 1, STONE)
            env.fill(gx - 1, gx + 2, g + 1, g + 2, gz - 1, gz + 2, STONE)
        self.pads = [(x, x, z, z, int(H[x, z]))] + self._targets
        env.goal = (gx, g + up + 1, gz)
        env.blocks[env.goal] = DIAMOND
        env.waypoints = [(a + 0.5, y + 1.0, b + 0.5) for a, _, b, _, y in self._targets]
        env.waypoints.append((gx + 0.5, float(g + up + 1), gz + 0.5))
        env.waypoint_index = 0
        self._rest = [0.0] * len(env.waypoints)
        for i in range(len(env.waypoints) - 2, -1, -1):
            self._rest[i] = self._rest[i + 1] + math.dist(env.waypoints[i], env.waypoints[i + 1])
        self._base = max(self._far(env), math.dist(env.pos, env.waypoints[0]) + self._rest[0] + 1.0)

run, task, mode, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
k = int(sys.argv[5]) if mode == "strays" else 0
_, opts = run_options.load(run)
policy = PPO.load(f"runs/{run}/model", device="cpu")
env = MinecraftEnv(task=FieldTask(sys.argv[5]) if mode == "field" else task, **opts)
path = []
tick = env._tick
def recorded(*a):
    tick(*a)
    path.append((*env.pos, env.height))
env._tick = recorded

def play(obs, actions=None):
    """Policy (or a fixed list of actions) to the end of the episode. Returns success and the actions used."""
    used = []
    for step in range(10**6):
        a = actions[step] if actions is not None else policy.predict(obs, deterministic=True)[0]
        used.append(a)
        obs, _, done, cut, info = env.step(a)
        if done or cut or (actions is not None and step == len(actions) - 1):
            return info["is_success"], used

def stray_cells(points, rng, k):
    """K air cells near the path that the player's body never came within 1 block of."""
    X, Y, Z = env.size
    pts = np.array(points)
    near = np.zeros(env.size, bool)
    far = np.ones(env.size, bool)
    for x, y, z, h in pts[::2]:
        x0, x1, z0, z1 = int(max(x - 4, 0)), int(min(x + 5, X)), int(max(z - 4, 0)), int(min(z + 5, Z))
        y0, y1 = int(max(math.floor(y) - 2, 1)), int(min(math.floor(y) + 4, Y))
        near[x0:x1, y0:y1, z0:z1] = True
    for x, y, z, h in pts:                                  # cells whose cube overlaps the body grown by 1 block
        x0, x1 = math.floor(x - 1.3), math.floor(x + 1.3)
        z0, z1 = math.floor(z - 1.3), math.floor(z + 1.3)
        y0, y1 = math.floor(y - 1.0), math.floor(y + h + 1.0)
        far[max(x0, 0):x1 + 1, max(y0, 0):y1 + 1, max(z0, 0):z1 + 1] = False
    cells = np.argwhere(near & far & (env.blocks == AIR))
    return [tuple(int(v) for v in c) for c in cells[rng.choice(len(cells), size=min(k, len(cells)), replace=False)]]

def where(cell, points):
    """A stray block relative to the nearest point of the path: level against the feet, and how far to the side."""
    pts = np.array(points)
    d = np.hypot(pts[:, 0] - cell[0] - 0.5, pts[:, 2] - cell[2] - 0.5)
    i = int(d.argmin())
    return cell[1] - math.floor(pts[i, 1] + 1e-6), min(int(d[i]), 4)

clean_ok = both = replay_ok = 0
by_place = defaultdict(lambda: [0, 0])
by_span = defaultdict(lambda: [0, 0, 0])
steps = defaultdict(lambda: [0, 0])
rng = np.random.default_rng(0)
for seed in range(60_000, 60_000 + n):
    obs, _ = env.reset(seed=seed)
    del path[:]
    ok, actions = play(obs)
    points = list(path)
    if mode == "field":
        s = by_span[env.waypoint_index]
        s[0] += 1; s[1] += ok; s[2] += len(actions)
        continue
    if mode == "strays":
        if not ok:
            continue
        clean_ok += 1
        obs, _ = env.reset(seed=seed)
        cells = stray_cells(points, rng, k)
        for c in cells:
            env.set_block(*c, STONE)
        again, _ = play(env._get_obs())
        both += again
        for c in cells:
            place = where(c, points)
            by_place[place][0] += 1
            by_place[place][1] += again
        obs, _ = env.reset(seed=seed)
        for c in cells:
            env.set_block(*c, STONE)
        replay_ok += play(env._get_obs(), actions)[0]
    else:
        inner = getattr(env.task, "current", env.task)
        heights = [p[4] for p in inner.pads]
        span = min(max(heights) - min(heights), 3)
        obs, _ = env.reset(seed=seed)
        ground = env.blocks[:, :min(heights) + 1, :]
        ground[(ground == AIR) | (ground == LAVA)] = STONE
        env._rebuild_obs_world()
        again, _ = play(env._get_obs())
        s = by_span[span]
        s[0] += 1; s[1] += ok; s[2] += again
        steps[span][0] += len(actions); steps[span][1] += len(_)

if mode == "strays":
    print(f"{run} {task} {k} stray: finished clean {clean_ok}/{n}; of those, with the strays {both / clean_ok:.3f}"
          f"  (clean keys replayed in the cluttered world: {replay_ok / clean_ok:.3f})", flush=True)
    if k == 1:
        for (level, side), (count, kept) in sorted(by_place.items()):
            print(f"    level {level:+d} from the feet, {side} to the side: {count:4d} courses, {kept / count:.2f} still finished")
elif mode == "field":
    total = sum(v[0] for v in by_span.values())
    done = sum(v[1] for v in by_span.values())
    print(f"{run} field {sys.argv[5]}: {total} courses, finished {done / total:.3f}; waypoints reached when it ended: "
          + ", ".join(f"{i}: {v[0] / total:.2f}" for i, v in sorted(by_span.items())), flush=True)
else:
    for span, (count, a, b) in sorted(by_span.items()):
        print(f"{run} {task} ground, highest platform {span}{'+' if span == 3 else ''} above it: {count:4d} courses, lava {a / count:.2f}, ground {b / count:.2f}; decisions per course {steps[span][0] / count:.0f} and {steps[span][1] / count:.0f}", flush=True)
