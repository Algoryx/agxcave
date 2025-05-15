#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------
# Generic training launcher for AGX Dynamics + skrl.
# Mirrors the Isaac-Lab runner script, but relies entirely on
# skrl.Runner to build models / memory / agent / trainer.
# ---------------------------------------------------------------
import argparse, importlib, os, random, sys, yaml, pickle
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

from datetime import datetime
from pathlib import Path

import skrl
from packaging import version
from skrl.utils import set_seed, wrapper as skrl_wrap

# ───── minimum skrl version ──────────────────────────────────── #
REQ_SKRL = "1.4.1"
if version.parse(skrl.__version__) < version.parse(REQ_SKRL):
    sys.exit(f"Need skrl>={REQ_SKRL}, found {skrl.__version__}")

# ───── CLI ───────────────────────────────────────────────────── #
P = argparse.ArgumentParser("Train skrl agent on AGX env")
# basic
P.add_argument("--task", required=True, help="Gym id (registered env)")
P.add_argument("--algorithm", default="PPO",
               choices=["AMP", "PPO", "IPPO", "MAPPO"])
P.add_argument("--num-envs", type=int, default=16)
P.add_argument("--seed", type=int, default=42)
P.add_argument("--timesteps", type=int, default=None)
P.add_argument("--checkpoint", type=str, default=None)
# video
P.add_argument("--video", action="store_true")
P.add_argument("--video_length", type=int, default=200)
P.add_argument("--video_interval", type=int, default=2000)
# env/vector
P.add_argument("--sync-env", action="store_true",
               help="Use SyncVectorEnv (else AsyncVectorEnv)")
# ml framework
P.add_argument("--ml-framework", default="torch",
               choices=["torch", "jax"])
args = P.parse_args()

# select runner class ------------------------------------------------- #
if args.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
else:
    from skrl.utils.runner.jax import Runner
    skrl.config.jax.backend = "jax" if args.ml_framework == "jax" else "numpy"

# seed ---------------------------------------------------------------- #
if args.seed == -1:
    args.seed = random.randint(0, 10000)
set_seed(args.seed)

# --------------------------------------------------------------------- #
# Pull agent-config entry-point from env registration
# --------------------------------------------------------------------- #
spec = gym.spec(args.task)
suffix  = "cfg_entry_point" if args.algorithm.lower() == "ppo" \
          else f"{args.algorithm.lower()}_cfg_entry_point"
key     = f"skrl_{suffix}"
if key not in spec.kwargs:
    sys.exit(f"Env {args.task} missing '{key}' in kwargs")

mod_path, obj_name = spec.kwargs[key].split(":")
CfgClass = getattr(importlib.import_module(mod_path), obj_name)
agent_cfg = CfgClass.to_dict()                 # -> dict for Runner

# override timesteps / seed
agent_cfg["seed"] = args.seed
if args.timesteps:
    agent_cfg["trainer"]["timesteps"] = args.timesteps

# --------------------------------------------------------------------- #
#  Logging directory & dumps
# --------------------------------------------------------------------- #
run_root = Path("logs") / "skrl_agx"
run_root.mkdir(parents=True, exist_ok=True)
run_dir  = run_root / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                       + f"_{args.algorithm.lower()}")
run_dir.mkdir()
# put path into cfg
agent_cfg["agent"]["experiment"]["directory"] = str(run_root)
agent_cfg["agent"]["experiment"]["experiment_name"] = run_dir.name
# dump cfg
(run_dir / "params").mkdir()
yaml.safe_dump(agent_cfg, open(run_dir / "params/agent.yaml", "w"))
pickle.dump(agent_cfg, open(run_dir / "params/agent.pkl", "wb"))

# --------------------------------------------------------------------- #
#  Vectorised env factory (already registered, so no imports)
# --------------------------------------------------------------------- #
def make_env(rank, *, headless=True):
    env = gym.make(args.task, seed=args.seed + rank, headless=headless)
    return skrl_wrap.wrap_env(env, wrapper="auto")

VecEnv = SyncVectorEnv if args.sync_env else AsyncVectorEnv
vec_env = VecEnv([lambda i=i: make_env(i, headless=not args.video)
                  for i in range(args.num_envs)])

# video wrapper (only works nicely with SyncVectorEnv & 1 env)
if args.video and args.sync_env and args.num_envs == 1:
    video_kwargs = dict(
        video_folder=str(run_dir / "videos"),
        step_trigger=lambda s: s % args.video_interval == 0,
        video_length=args.video_length,
        disable_logger=True,
    )
    vec_env = gym.wrappers.RecordVideo(vec_env, **video_kwargs)

# --------------------------------------------------------------------- #
#  skrl Runner  (builds everything internally)
# --------------------------------------------------------------------- #
runner = Runner(vec_env, agent_cfg)

if args.checkpoint:
    runner.agent.load(args.checkpoint)

runner.run()
vec_env.close()
