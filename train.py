# train.py
import argparse
from functools import partial

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

import run_options
from anchor import ReplayAnchor
from clone import CloneDemo
from curriculum import BackwardCurriculum
from env import MinecraftEnv
from spread import SpreadVecEnv
from warmup import CriticWarmup
from env.mc_env import FINE_TURN_BINS

# cli options for easy experimentation
# > uv run train.py --task reach --seed 1 --steps 1000000
parser = argparse.ArgumentParser()
parser.add_argument("--task", default="reach")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=100_000)
parser.add_argument("--name", type=str, default=None)
parser.add_argument("--init", type=str, default=None,
                    help="start from the saved model of this run (a warm start, or to carry on "
                         "training) instead of a new one; its environment options are reused")
parser.add_argument("--device", default="cpu",
                    help="where the network is run and updated: cpu, cuda, cuda:1. The worlds are always stepped on "
                         "the CPU. Worth it where gradient steps are slow on the CPU (7 times slower on an AVX2 "
                         "core than on an M-series one); on a Mac it is not")
# experiment options
parser.add_argument("--grid-frame", choices=["agent", "world"], default="agent",
                    help="block grid turned to face the way the agent faces, or fixed to the world axes")
parser.add_argument("--grid", choices=["front", "full"], default="front",
                    help="see only the blocks in front, or all around")
parser.add_argument("--shaping", choices=["discounted", "none"], default="discounted",
                    help="potential-based reward shaping on, or off (sparse reward only)")
parser.add_argument("--ticks", type=int, default=4,
                    help="game ticks each decision is held for (20 ticks = 1 second); the time limit "
                         "stays 60 seconds, so fewer ticks means more decisions per episode")
parser.add_argument("--turn", choices=["coarse", "fine"], default="coarse",
                    help="turn speeds on offer: coarse is 1, 3 or 10 degrees per tick; fine adds 0.1 and 0.3, "
                         "so the player can line its facing up exactly")
parser.add_argument("--gamma", type=float, default=0.99,
                    help="discount per decision, for PPO and for the reward shaping; 0.99 is the SB3 default. "
                         "At 2 ticks, 0.995 looks as far ahead in game time as 0.99 does at 4")
parser.add_argument("--step-penalty", type=float, default=None,
                    help="cost of each decision (default: the task's own, 0.01)")
parser.add_argument("--lava", choices=["shown", "hidden", "channel"], default="shown",
                    help="how the block grid shows lava: as -1 among the solid cells, as air, or in a grid of its own "
                         "(see lava in env/mc_env.py)")
parser.add_argument("--ent-coef", type=float, default=0.0,
                    help="PPO entropy bonus weight; 0.0 is the SB3 default")
parser.add_argument("--clip-range", type=float, default=0.2,
                    help="PPO clip threshold (epsilon); 0.2 is the SB3 default")
parser.add_argument("--lr", type=float, default=3e-4, help="learning rate; 3e-4 is the SB3 default")
parser.add_argument("--target-kl", type=float, default=None,
                    help="stop a round's passes over its data once the policy has moved this far from the one that "
                         "gathered it (approximate KL divergence); the SB3 default is no limit")
parser.add_argument("--sharpen", type=float, default=1.0,
                    help="multiply the loaded policy's logits by this before training (with --init). Training plays "
                         "by drawing keys from the policy's chances, not by taking the likeliest. A student from "
                         "dagger.py has much flatter chances than its teachers (entropy 3 to 4 against 1 to 1.7), so "
                         "drawn keys play far worse than its likeliest ones: 2 or 3 brings it back to its teachers' level")
parser.add_argument("--critic-warmup", type=int, default=0,
                    help="decisions at the start during which only the value estimate is trained and the policy is "
                         "held as it is (see warmup.py); for a policy that PPO did not train")
# for tasks that start from a recorded demo (neo3back, mixback); see curriculum.py
parser.add_argument("--back-threshold", type=float, default=0.5,
                    help="share of episodes started at the frontier (the earliest start point) that must "
                         "succeed before it moves one decision earlier")
parser.add_argument("--back-spread", type=float, default=0.5,
                    help="share of demo episodes started from a random point after the frontier")
parser.add_argument("--back-start", type=int, default=None,
                    help="point of the demo to begin at (default: its end); to carry on a run, give the "
                         "last demo_start in its curriculum.csv")
parser.add_argument("--clone-steps", type=int, default=0,
                    help="gradient steps of the cloning term before each round: toward the demo's keys, until the "
                         "curriculum reaches the demo's start (see clone.py). 0 is off; PPO takes 2,560 steps a round")
parser.add_argument("--clone-window", type=int, default=None,
                    help="clone only the demo points up to this many after the frontier (default: the whole demo)")
parser.add_argument("--anchor-steps", type=int, default=0,
                    help="gradient steps before each round that pull the policy back toward what it did when "
                         "training began, on states from its own play then (see anchor.py); 0 is off")
parser.add_argument("--anchor-states", type=int, default=100_000, help="states the anchor keeps")
parser.add_argument("--anchor-task", default=None,
                    help="courses the anchor's states come from (default: the training task). When training adds "
                         "courses the starting policy fails on, name the ones it already plays well: anchored on "
                         "the new ones too, it would be pulled back toward failing them")
parser.add_argument("--save-every", type=int, default=0,
                    help="also save the model every this many decisions, in the run's checkpoints folder; 0 is off")
parser.add_argument("--envs", type=int, default=8,
                    help="environments stepped side by side. A round stays 16,384 decisions, so each gives "
                         "16,384 / envs of them; more envs gather faster because the policy is run once for all")
parser.add_argument("--processes", type=int, default=1,
                    help="processes the environments are shared out over (see spread.py). Worth it from about 16 "
                         "environments per process: 8 processes with 32 each gather about 3 times as fast as one "
                         "process, 8 with 4 each hardly faster at all")
parser.add_argument("--batch-size", type=int, default=64,
                    help="decisions per gradient step. A round is 10 passes over its 16,384 decisions, so 64 is "
                         "2,560 steps a round and 256 is 640: much faster, but fewer, larger steps")
args = parser.parse_args()

if __name__ == "__main__":      # worker processes import this file too, and must stop here
    # One computation thread: the network is small, and splitting its sums over threads costs more than it
    # saves (a round took 30% longer on four). It also lets several runs share the machine.
    torch.set_num_threads(1)

    run_name = f"ppo_{args.task}_seed{args.seed}" if args.name is None else args.name

    # saved next to the model, so eval/replay/pretty build the same environment
    env_options = {"grid_frame": args.grid_frame, "grid": args.grid, "shaping": args.shaping}
    if args.ticks != 4:
        env_options |= {"action_repeat": args.ticks, "max_steps": 1200 // args.ticks}
    if args.turn == "fine":
        env_options["turn_bins"] = list(FINE_TURN_BINS)
    if args.gamma != 0.99:
        env_options["gamma"] = args.gamma
    if args.step_penalty is not None:
        env_options["step_penalty"] = args.step_penalty
    if args.lava != "shown":
        env_options["lava"] = args.lava
    if args.init:
        # the loaded policy only makes sense on the observations it learned from
        _, env_options = run_options.load(args.init)
    run_options.save(run_name, args.task, env_options, init=args.init)

    make = partial(MinecraftEnv, task=args.task, **env_options)
    worlds = {"n_envs": args.envs, "seed": args.seed, "monitor_dir": f"runs/{run_name}",
              "monitor_kwargs": {"info_keywords": ("is_success",)}}
    env = make_vec_env(make, **worlds) if args.processes == 1 else SpreadVecEnv(make, processes=args.processes, **worlds)

    sizes = {"n_steps": 16_384 // args.envs, "batch_size": args.batch_size}
    if args.init:
        model = PPO.load(f"runs/{args.init}/model", env=env, device=args.device, verbose=1, **sizes,
                         ent_coef=args.ent_coef, clip_range=args.clip_range, gamma=args.gamma,
                         learning_rate=args.lr, target_kl=args.target_kl)
        model.set_random_seed(args.seed)
        if args.sharpen != 1.0:
            model.policy.action_net.weight.data *= args.sharpen
            model.policy.action_net.bias.data *= args.sharpen
    else:
        model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, device=args.device, ent_coef=args.ent_coef,
                    clip_range=args.clip_range, gamma=args.gamma, learning_rate=args.lr, target_kl=args.target_kl, **sizes)

    callback = None
    if max(env.env_method("call_task", "demo_points")) > 0:
        callback = BackwardCurriculum(threshold=args.back_threshold, spread=args.back_spread, start=args.back_start,
                                      log_path=f"runs/{run_name}/curriculum.csv")
        if args.clone_steps:
            callback = CallbackList([callback, CloneDemo(callback, env_options, steps=args.clone_steps, window=args.clone_window)])

    extra = [CriticWarmup(args.critic_warmup)] if args.critic_warmup else []
    if args.anchor_steps:
        # made after --sharpen, so the policy anchored to is the sharpened one
        back = (args.back_start, args.back_spread) if callback is not None and args.back_start is not None else None
        extra.append(ReplayAnchor(args.anchor_task or args.task, env_options, steps=args.anchor_steps, states=args.anchor_states, back=back,
                                  seed=args.seed))
    if args.save_every:
        # counted in steps of all the environments together
        extra.append(CheckpointCallback(max(args.save_every // args.envs, 1), f"runs/{run_name}/checkpoints", "model"))
    if extra:
        callback = CallbackList([c for c in (callback, *extra) if c is not None])

    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(f"runs/{run_name}/model")
