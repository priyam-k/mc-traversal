"""Merge several trained policies into one new network (DAgger).

    uv run dagger.py --name merged_256_seed0 --width 256

Each kind of course has a teacher: a policy that is already good at it. The
student is a new network, of any size, that has never played. It is trained
to do, in every state, what the teacher for that course would do there.

Copying a teacher's own play is not enough. A student that copies only the
states its teacher visits has never seen what to do one step off the
teacher's line, and it will be off that line, because it is not a perfect
copy; from there its mistakes pile up. DAgger fixes which states are in the
lesson:

    round 0     the teachers play. Every state they pass through is kept,
                with what the teacher wanted to do in it.
    each round  the student is fitted to all the states kept so far. Then the
                student plays, and every state IT passes through is kept,
                again with what the teacher would have done there. So the
                lesson grows to cover the places the student actually goes,
                its own mistakes included, each with the teacher's answer.

What a teacher "wanted to do" is kept whole: its chance for every key (its
logits), not only its top choice, and its estimate of what the state is
worth. The student is fitted to both. It then starts further training with
the teachers' doubt and their value estimates, not with false certainty and a
blank critic.

No reward is used anywhere here, and the teachers are not kept: what is saved
is the student alone, in the same format train.py saves, so it can be tested
(breakdown.py, plan_eval.py), filmed, and trained on with --init.

Which teacher answers is decided by the course, which the trainer knows; the
student is never told, and has to tell from what it sees, as with MixTask.
"""

import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO

import run_options
from env import MinecraftEnv

# The courses the student plays, how many of the 32 environments each gets, and who teaches it.
# "neo3spec" is the 3-block neo: three quarters started from a point of the recorded run, a quarter from the pad.
COURSES = [("chainx", 6, "generalist"), ("neos", 3, "generalist"), ("scatterf", 11, "generalist"),
           ("sprawlr", 4, "generalist"), ("neo3spec", 8, "specialist")]

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="folder to save the student in, inside runs/")
parser.add_argument("--generalist", default="ppo_mixfocus_seed0")
parser.add_argument("--specialist", default="spec_neo3pad_seed0", help="the teacher on 3-block neo courses")
parser.add_argument("--width", type=int, default=256, help="units in each of the student's two hidden layers")
parser.add_argument("--rounds", type=int, default=10, help="rounds after round 0")
parser.add_argument("--decisions", type=int, default=150_000, help="states kept per round")
parser.add_argument("--steps", type=int, default=4000, help="gradient steps per round, on batches of 1024 states")
parser.add_argument("--lava", choices=["shown", "hidden", "channel"], default="shown",
                    help="how the student sees lava (see lava in env/mc_env.py). Teachers trained with it shown "
                         "can teach a student that has it hidden or in a channel: they are then asked "
                         "what they would do with it hidden")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.set_num_threads(4)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

_, env_options = run_options.load(args.generalist)
if run_options.load(args.specialist)[1] != env_options:
    raise SystemExit("The teachers were trained on different observations or keys; one student cannot copy both.")
if args.lava != "shown":
    env_options["lava"] = args.lava
teachers = {"generalist": PPO.load(f"runs/{args.generalist}/model", device="cpu").policy,
            "specialist": PPO.load(f"runs/{args.specialist}/model", device="cpu").policy}

envs, taught_by, kind = [], [], []
for name, count, teacher in COURSES:
    for _ in range(count):
        env = MinecraftEnv(task=name, **env_options)
        if name == "neo3spec":                     # starts from anywhere on the recorded run: mostly a random
            env.call_task("set_demo_start", 0, 0.8)   # point of it, a fifth of the time its beginning
        envs.append(env)
        taught_by.append(teacher)
        kind.append(name)
taught_by, kind = np.array(taught_by), np.array(kind)
splits = list(np.cumsum(envs[0].action_space.nvec)[:-1])

student = PPO("MlpPolicy", envs[0], seed=args.seed, device="cpu", gamma=env_options.get("gamma", 0.99),
              n_steps=512, batch_size=256, policy_kwargs={"net_arch": {"pi": [args.width] * 2, "vf": [args.width] * 2}})
run_options.save(args.name, "mixall", env_options, init=None)


def outputs(policy, obs):
    """A policy's logits (one block per key group, side by side) and its value estimate."""
    features = policy.extract_features(obs)
    return (policy.action_net(policy.mlp_extractor.forward_actor(features)),
            policy.value_net(policy.mlp_extractor.forward_critic(features))[:, 0])


def answers(obs):
    """What each state's teacher would do in it."""
    obs = torch.as_tensor(obs, dtype=torch.float32)
    logits, values = torch.zeros(len(obs), int(splits[-1] + envs[0].action_space.nvec[-1])), torch.zeros(len(obs))
    with torch.no_grad():
        for name, policy in teachers.items():
            rows = torch.as_tensor(taught_by == name)
            # a teacher reads only as much as it was trained on: with lava in a channel, the part before it
            logits[rows], values[rows] = outputs(policy, obs[rows, :policy.observation_space.shape[0]])
    return logits, values


def choose(logits, sample):
    """Keys from logits: drawn at random where sample is set, else the likeliest."""
    parts = torch.tensor_split(logits, splits, dim=1)
    drawn = torch.stack([torch.distributions.Categorical(logits=p).sample() for p in parts], dim=1)
    top = torch.stack([p.argmax(dim=1) for p in parts], dim=1)
    return torch.where(torch.as_tensor(sample)[:, None], drawn, top).numpy()


def play(decisions, student_plays):
    """Run all the environments for `decisions` states. Returns the states,
    the teachers' answers in them, and how the episodes that were played with
    the likeliest keys went, by course."""
    seen, wanted, worth = [], [], []
    done = {name: [0, 0] for name, _, _ in COURSES}
    obs = np.array([env.reset(seed=int(rng.integers(2**31)))[0] for env in envs])
    sample = rng.random(len(envs)) < 0.5            # half the episodes draw their keys, half take the likeliest
    while len(seen) * len(envs) < decisions:
        logits, values = answers(obs)
        seen.append(obs.astype(np.float16))
        wanted.append(logits.numpy())
        worth.append(values.numpy())
        if student_plays:
            with torch.no_grad():
                logits = outputs(student.policy, torch.as_tensor(obs, dtype=torch.float32))[0]
        actions = choose(logits, sample)
        obs = obs.copy()
        for i, env in enumerate(envs):
            obs[i], _, terminated, truncated, info = env.step(actions[i])
            if terminated or truncated:
                if not sample[i]:
                    done[kind[i]][0] += info["is_success"]
                    done[kind[i]][1] += 1
                obs[i], _ = env.reset(seed=int(rng.integers(2**31)))
                sample[i] = rng.random() < 0.5
    return np.concatenate(seen), np.concatenate(wanted), np.concatenate(worth), done


def fit(states, wanted, worth, steps):
    """Fit the student to the teachers' answers. The loss on the keys is the
    KL divergence from the teacher's chances to the student's, summed over
    the key groups: zero when the student gives every key the chance the
    teacher does. The loss on the value is the squared error."""
    optimizer = torch.optim.Adam(student.policy.parameters(), lr=3e-4)
    for _ in range(steps):
        rows = rng.integers(len(states), size=1024)
        obs = torch.as_tensor(states[rows].astype(np.float32))
        target, value_target = torch.as_tensor(wanted[rows]), torch.as_tensor(worth[rows])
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
        same = (torch.as_tensor(choose(logits, np.zeros(len(rows), dtype=bool)))
                == torch.as_tensor(choose(target, np.zeros(len(rows), dtype=bool)))).all(dim=1).float().mean()
    return apart.item(), value_loss.item(), same.item()


def line(done):
    return "  ".join(f"{name} {made / max(n, 1):.2f} ({n})" for name, (made, n) in done.items())


start = time.time()
states, wanted, worth, done = play(args.decisions, student_plays=False)
print(f"round 0, the teachers play: {line(done)}", flush=True)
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
