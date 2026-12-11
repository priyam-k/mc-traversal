"""Teach a policy to ignore blocks that cannot matter, by cloning (no reward).

    uv run ignore.py --teacher ft256_a64_seed0 --name ft256_ignore_seed0

The teacher is a trained policy. It is always shown the course as it was built. The student plays the
same course with stray blocks added where they cannot change how it is played (strays.py), and is
fitted to do, in every state, what the teacher would do in that state with the strays taken away. To
match the teacher it has to stop reacting to them.

Which states are in the lesson is decided as in dagger.py: in round 0 the teacher plays, after that the
student does, and every state passed through is kept with the teacher's answer for it (its chance for
every key and its value estimate).

    --student teacher   the student starts as a copy of the teacher (the default)
              flat      a new plain network
              conv      a new network that reads the grid through 3D filters (convnet.py)
    --strays N          each course gets no strays a quarter of the time, else 1 to N of them.
                        0: none ever, which makes this a plain copy of one teacher into a new network.

It cannot teach anything the teacher does not know, and a block that IS in the way is not a stray.
"""

import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO

import run_options
from convnet import GridConv
from env import AIR, STONE, MinecraftEnv
from strays import record_path, stray_cells

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", required=True, help="the run to copy")
parser.add_argument("--name", required=True, help="folder to save the student in, inside runs/")
parser.add_argument("--student", choices=["teacher", "flat", "conv"], default="teacher")
parser.add_argument("--width", type=int, default=256, help="units in each hidden layer of a new student")
parser.add_argument("--strays", type=int, default=12, help="most strays on a course")
parser.add_argument("--rounds", type=int, default=10, help="rounds after round 0")
parser.add_argument("--decisions", type=int, default=150_000, help="states kept per round")
parser.add_argument("--steps", type=int, default=4000, help="gradient steps per round, on batches of 1024 states")
parser.add_argument("--lr", type=float, help="default: 1e-4 for a copy of the teacher, 3e-4 for a new network")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--device", default="cpu", help="where the fitting is done: cpu, cuda, cuda:1, mps. "
                                                    "Playing stays on the CPU, where small batches are quicker")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

task, env_options = run_options.load(args.teacher)
teacher = PPO.load(f"runs/{args.teacher}/model", device="cpu").policy
envs = [MinecraftEnv(task=task, **env_options) for _ in range(32)]
for env in envs:
    env.call_task("set_demo_start", 0, 0.8)        # courses with a recorded run start from anywhere on it
paths = [record_path(env) for env in envs]
placed = [[] for _ in envs]                        # the strays on each environment's course
count = [0] * len(envs)
splits = list(np.cumsum(envs[0].action_space.nvec)[:-1])

if args.student == "teacher":
    student = PPO.load(f"runs/{args.teacher}/model", env=envs[0], device="cpu")
else:
    kwargs = {"net_arch": {"pi": [args.width] * 2, "vf": [args.width] * 2}}
    if args.student == "conv":
        kwargs |= {"features_extractor_class": GridConv, "features_extractor_kwargs": {"grid_shape": envs[0]._grid_shape}}
    student = PPO("MlpPolicy", envs[0], seed=args.seed, device="cpu", gamma=env_options.get("gamma", 0.99),
                  n_steps=512, batch_size=256, policy_kwargs=kwargs)
lr = args.lr or (1e-4 if args.student == "teacher" else 3e-4)
run_options.save(args.name, task, env_options, init=args.teacher)


def outputs(policy, obs):
    """A policy's logits (one block per key group, side by side) and its value estimate."""
    features = policy.extract_features(obs)
    return (policy.action_net(policy.mlp_extractor.forward_actor(features)),
            policy.value_net(policy.mlp_extractor.forward_critic(features))[:, 0])


def likeliest(logits):
    return torch.stack([p.argmax(dim=1) for p in torch.tensor_split(logits, splits, dim=1)], dim=1)


def choose(logits, sample):
    """Keys from logits: drawn at random where sample is set, else the likeliest."""
    parts = torch.tensor_split(logits, splits, dim=1)
    drawn = torch.stack([torch.distributions.Categorical(logits=p).sample() for p in parts], dim=1)
    return torch.where(torch.as_tensor(sample)[:, None], drawn, likeliest(logits)).numpy()


def new_course(i):
    """Start environment i on a new course, with strays. Returns what the student sees."""
    env, seed = envs[i], int(rng.integers(2**31))
    obs, _ = env.reset(seed=seed)
    count[i] = 0 if args.strays == 0 or rng.random() < 0.25 else int(rng.integers(1, args.strays + 1))
    placed[i] = []
    if count[i]:
        del paths[i][:]
        while True:                                # the teacher plays it clean, to find where it goes
            with torch.no_grad():
                keys = likeliest(outputs(teacher, torch.as_tensor(obs[None]))[0])[0].numpy()
            obs, _, terminated, truncated, _ = env.step(keys)
            if terminated or truncated:
                break
        path = list(paths[i])
        obs, _ = env.reset(seed=seed)
        placed[i] = stray_cells(env, path, rng, count[i])
        for cell in placed[i]:
            env.set_block(*cell, STONE)
        obs = env._get_obs()
    return obs


def clean_view(i):
    """What environment i's player would see with the strays taken away."""
    env = envs[i]
    if not placed[i]:
        return env._get_obs()
    for cell in placed[i]:
        env.set_block(*cell, AIR)
    obs = env._get_obs()
    for cell in placed[i]:
        env.set_block(*cell, STONE)
    return obs


def play(decisions, student_plays):
    """Run all the environments for `decisions` states. Returns what the student saw, the teacher's
    answers, and how the episodes played with the likeliest keys went, by how many strays they had."""
    seen, wanted, worth = [], [], []
    done = {"no strays": [0, 0], "1 to 4": [0, 0], "5 or more": [0, 0]}
    obs = np.array([new_course(i) for i in range(len(envs))])
    sample = rng.random(len(envs)) < 0.5            # half the episodes draw their keys, half take the likeliest
    while len(seen) * len(envs) < decisions:
        clean = np.array([clean_view(i) for i in range(len(envs))])
        with torch.no_grad():
            logits, values = outputs(teacher, torch.as_tensor(clean))
            seen.append(obs.astype(np.float16))
            wanted.append(logits.numpy())
            worth.append(values.numpy())
            if student_plays:
                logits = outputs(student.policy, torch.as_tensor(obs))[0]
        actions = choose(logits, sample)
        obs = obs.copy()
        for i, env in enumerate(envs):
            obs[i], _, terminated, truncated, info = env.step(actions[i])
            if terminated or truncated:
                if not sample[i]:
                    group = done["no strays" if count[i] == 0 else "1 to 4" if count[i] <= 4 else "5 or more"]
                    group[0] += info["is_success"]
                    group[1] += 1
                obs[i] = new_course(i)
                sample[i] = rng.random() < 0.5
    return np.concatenate(seen), np.concatenate(wanted), np.concatenate(worth), done


def fit(states, wanted, worth, steps):
    """Fit the student to the teacher's answers: KL divergence from the teacher's chances to the
    student's, summed over the key groups, plus a little of the squared error on the value."""
    student.policy.to(args.device)
    optimizer = torch.optim.Adam(student.policy.parameters(), lr=lr)
    for _ in range(steps):
        rows = rng.integers(len(states), size=1024)
        obs = torch.as_tensor(states[rows].astype(np.float32), device=args.device)
        target = torch.as_tensor(wanted[rows], device=args.device)
        value_target = torch.as_tensor(worth[rows], device=args.device)
        logits, values = outputs(student.policy, obs)
        apart = 0.0
        for mine, theirs in zip(torch.tensor_split(logits, splits, dim=1), torch.tensor_split(target, splits, dim=1)):
            theirs = torch.log_softmax(theirs, dim=1)
            apart = apart + (theirs.exp() * (theirs - torch.log_softmax(mine, dim=1))).sum(dim=1).mean()
        value_loss = ((values - value_target) ** 2).mean()
        optimizer.zero_grad()
        (apart + 0.05 * value_loss).backward()
        optimizer.step()
    with torch.no_grad():                           # on the last batch
        same = (likeliest(logits) == likeliest(target)).all(dim=1).float().mean()
    student.policy.to("cpu")
    return apart.item(), value_loss.item(), same.item()


def line(done):
    return "  ".join(f"{name} {made / max(n, 1):.2f} ({n})" for name, (made, n) in done.items() if n)


start = time.time()
states, wanted, worth, done = play(args.decisions, student_plays=False)
print(f"round 0, the teacher plays: {line(done)}", flush=True)
for r in range(1, args.rounds + 1):
    apart, value_loss, same = fit(states, wanted, worth, args.steps)
    more = play(args.decisions, student_plays=True)
    states, wanted, worth = (np.concatenate([old, new]) for old, new in zip((states, wanted, worth), more[:3]))
    print(f"round {r}: fitted to {len(states) - len(more[0]):,} states, KL {apart:.4f}, value error {value_loss:.2f}, "
          f"same keys as the teacher in {same:.2f} of states; then the student plays: {line(more[3])}  "
          f"[{time.time() - start:.0f} s]", flush=True)
apart, value_loss, same = fit(states, wanted, worth, 2 * args.steps)
print(f"last fit, to {len(states):,} states: KL {apart:.4f}, value error {value_loss:.2f}, same keys in {same:.2f}")
student.save(f"runs/{args.name}/model")
print(f"saved runs/{args.name}/model")
