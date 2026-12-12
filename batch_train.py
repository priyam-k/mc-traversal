"""PPO on terrain with the batched simulator (env/batch.py): thousands of
players stepped together, and gradient steps on large batches.

train.py gathers a round with 32 environments, one after another in Python,
and then takes 640 small gradient steps on it. Here a round is gathered by
thousands of players at once, and the update is a few hundred steps on
batches of thousands, so each operation, on the simulator and on the network
alike, does a lot of work. That is what a GPU needs to be worth using.

The loop is PPO as SB3 runs it (the same loss, advantages, and handling of
episodes that run out of time), written out because SB3's own loop steps its
environments through numpy on the CPU. The policy is an SB3 one and is saved
as an SB3 model, so eval, terrain_eval, pretty and the policy server load it
like any other run.

Only terrain so far: the courses are not in the batched simulator. The anchor
(anchor.py) and the critic warm-up (warmup.py) are train.py's.

> uv run batch_train.py --init clone_flat_strays_seed0 --name bterra_seed0 --steps 100000000 --device cuda:1
"""
import argparse
import os
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

import run_options
from anchor import ReplayAnchor
from env.batch import BatchTerrain
from env.terrain import TerrainTask

parser = argparse.ArgumentParser()
parser.add_argument("--init", required=True, help="the run to start from; its observation options are reused")
parser.add_argument("--name", required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=100_000_000, help="decisions in all, over all the players")
parser.add_argument("--device", default="cpu", help="where the simulator and the network run: cpu, cuda, cuda:1")
parser.add_argument("--players", type=int, default=4096, help="players stepped together")
parser.add_argument("--rollout", type=int, default=64, help="decisions each player makes in a round; a round is players x rollout")
parser.add_argument("--batch-size", type=int, default=8192, help="decisions per gradient step")
parser.add_argument("--epochs", type=int, default=10, help="passes over a round's decisions; 10 is SB3's and train.py's")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--gamma", type=float, default=None, help="discount (default: the starting run's)")
parser.add_argument("--gae-lambda", type=float, default=0.95)
parser.add_argument("--clip-range", type=float, default=0.2)
parser.add_argument("--ent-coef", type=float, default=0.0)
parser.add_argument("--vf-coef", type=float, default=0.5)
parser.add_argument("--critic-warmup", type=int, default=0, help="decisions at the start with the policy held as it is (see warmup.py)")
parser.add_argument("--anchor-steps", type=int, default=0, help="as train.py's: gradient steps before each round toward the starting policy")
parser.add_argument("--anchor-states", type=int, default=100_000)
parser.add_argument("--anchor-task", default="mixall", help="courses the anchor's states come from, played in the ordinary simulator")
parser.add_argument("--worlds", type=int, default=256, help="terrain worlds in the pool; 256 is TerrainTask's")
parser.add_argument("--save-every", type=int, default=0, help="also save the model every this many decisions")
parser.add_argument("--step-penalty", type=float, default=None, help="cost of each decision (default: the starting run's)")
parser.add_argument("--sneak-penalty", type=float, default=0.0, help="cost of each decision with the crouch key held")
parser.add_argument("--facing-penalty", type=float, default=0.0,
                    help="cost of each decision ended with the back to the waypoint; half of it side-on, none facing it")
parser.add_argument("--sight", type=float, default=None, help="furthest a waypoint is placed (default: as the starting run, else pathfind.SIGHT)")
parser.add_argument("--straight", type=float, default=None,
                    help="how far a route may bend from the line to its waypoint (default: as the starting run, else pathfind.STRAIGHT)")
args = parser.parse_args()

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    _, env_options = run_options.load(args.init)
    assert (env_options.get("grid"), env_options.get("grid_frame"), env_options.get("lava")) == ("front", "agent", "channel"), \
        "the batched simulator only has the front grid, turned to the player, with lava in its own grid"
    gamma = args.gamma or env_options.get("gamma", 0.99)
    env_options["gamma"] = gamma
    if args.step_penalty is not None:
        env_options["step_penalty"] = args.step_penalty
    costs = {name: value for name, value in (("sneak_penalty", args.sneak_penalty), ("facing_penalty", args.facing_penalty)) if value}
    waypoints = run_options.place_waypoints(args.init, args.sight, args.straight)
    run_options.save(args.name, "terrain", env_options, init=args.init, waypoints=waypoints, reward=costs)

    model = PPO.load(f"runs/{args.init}/model", device=args.device)
    model.set_logger(configure(None, []))           # the anchor writes its numbers here; they are printed below
    policy, device = model.policy, model.device
    for group in policy.optimizer.param_groups:
        group["lr"] = args.lr
    weights = [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]

    started = time.time()
    task = TerrainTask(worlds=args.worlds)
    batch = BatchTerrain.of(task, range(task.first, task.first + task.worlds), args.players, device=device, seed=args.seed,
                            action_repeat=env_options.get("action_repeat", 4), max_steps=env_options.get("max_steps", 300),
                            turn_bins=env_options["turn_bins"], gamma=gamma, step_penalty=env_options.get("step_penalty", 0.01), **costs)
    print(f"{task.worlds} worlds and {len(batch.cost):,} routes ready after {time.time() - started:.0f} s"
          f"   (waypoints up to {waypoints[0]:g} blocks off, routes bending up to {waypoints[1]:g} from the line)", flush=True)
    print(f"each decision costs {batch.step_penalty:g}; crouching {batch.sneak_penalty:g} more; back to the waypoint {batch.facing_penalty:g} more", flush=True)

    anchor = None
    if args.anchor_steps:
        anchor = ReplayAnchor(args.anchor_task, env_options, steps=args.anchor_steps, states=args.anchor_states, seed=args.seed)
        anchor.init_callback(model)
        anchor._on_training_start()

    N, T = args.players, args.rollout
    buffer = {"obs": torch.zeros((T, N, policy.observation_space.shape[0]), device=device),
              "actions": torch.zeros((T, N, len(policy.action_space.nvec)), dtype=torch.long, device=device),
              **{name: torch.zeros((T, N), device=device) for name in ("values", "log_probs", "rewards", "starts", "advantages")}}
    batch.reset()
    obs, starts = batch.observation(), torch.ones(N, device=device)
    done, saved, began = 0, 0, time.time()
    while done < args.steps:
        frozen = done < args.critic_warmup
        for weight in weights:
            weight.requires_grad_(not frozen)
        if anchor is not None:
            anchor._on_rollout_start()

        # ---- a round of play
        t0 = time.time()
        ended = reached = 0
        with torch.no_grad():
            for t in range(T):
                actions, values, log_probs = policy(obs)
                buffer["obs"][t], buffer["actions"][t], buffer["starts"][t] = obs, actions, starts
                buffer["values"][t], buffer["log_probs"][t] = values[:, 0], log_probs
                obs, reward, terminated, truncated, success = batch.step(actions)
                reward = reward.to(torch.float32)
                if truncated.any():
                    # out of time is not an ending the player caused: count what the critic expected still to come
                    reward[truncated] += gamma * policy.predict_values(batch.last[truncated])[:, 0]
                buffer["rewards"][t] = reward
                starts = (terminated | truncated).to(torch.float32)
                ended, reached = ended + int(starts.sum()), reached + int(success.sum())
            # advantages (GAE), from the last decision back
            following, running = policy.predict_values(obs)[:, 0], torch.zeros(N, device=device)
            carries = 1.0 - starts
            for t in reversed(range(T)):
                delta = buffer["rewards"][t] + gamma * following * carries - buffer["values"][t]
                running = delta + gamma * args.gae_lambda * carries * running
                buffer["advantages"][t] = running
                following, carries = buffer["values"][t], 1.0 - buffer["starts"][t]
        played = time.time() - t0

        # ---- the update
        t0 = time.time()
        flat = {name: value.flatten(0, 1) for name, value in buffer.items()}
        returns = flat["advantages"] + flat["values"]
        kls, clipped, value_losses = [], [], []
        for epoch in range(args.epochs):
            order = torch.randperm(N * T, device=device)
            for rows in order.split(args.batch_size):
                values, log_prob, entropy = policy.evaluate_actions(flat["obs"][rows], flat["actions"][rows])
                advantages = flat["advantages"][rows]
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - flat["log_probs"][rows])
                policy_loss = -torch.min(advantages * ratio, advantages * ratio.clamp(1 - args.clip_range, 1 + args.clip_range)).mean()
                value_loss = torch.nn.functional.mse_loss(returns[rows], values[:, 0])
                loss = policy_loss - args.ent_coef * entropy.mean() + args.vf_coef * value_loss
                policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                policy.optimizer.step()
                with torch.no_grad():
                    log_ratio = log_prob - flat["log_probs"][rows]
                    kls.append(((torch.exp(log_ratio) - 1) - log_ratio).mean())
                    clipped.append(((ratio - 1).abs() > args.clip_range).float().mean())
                    value_losses.append(value_loss.detach())
        updated = time.time() - t0

        done += N * T
        model.num_timesteps = done
        explained = 1 - (returns - flat["values"]).var() / returns.var()
        line = (f"{done / 1e6:8.2f}M  reached {reached / max(ended, 1):6.1%} of {ended:6,} episodes   "
                f"{done / (time.time() - began):8,.0f} decisions/s (play {played:.1f} s, update {updated:.1f} s)   "
                f"kl {torch.stack(kls).mean():.4f}  clipped {torch.stack(clipped).mean():.3f}  "
                f"value loss {torch.stack(value_losses).mean():.3f}  explained {explained:.2f}")
        if anchor is not None:
            line += f"  anchor kl {model.logger.name_to_value['anchor/kl_before']:.4f} to {model.logger.name_to_value['anchor/kl_after']:.4f}"
        print(line + ("  (policy held)" if frozen else ""), flush=True)
        if args.save_every and done // args.save_every > saved:
            saved = done // args.save_every
            os.makedirs(f"runs/{args.name}/checkpoints", exist_ok=True)
            model.save(f"runs/{args.name}/checkpoints/model_{saved * args.save_every}_steps")

    for weight in weights:
        weight.requires_grad_(True)
    model.save(f"runs/{args.name}/model")
    print(f"saved runs/{args.name}/model after {time.time() - began:.0f} s", flush=True)
