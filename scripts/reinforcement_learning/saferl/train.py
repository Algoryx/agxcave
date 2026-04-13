# Karam Daaboul | daaboul@fzi.de

"""Safe-RL training script for AGX Cave environments."""

import os
import sys
import argparse
from datetime import datetime
import multiprocessing as mp
import torch
import numpy as np
import gymnasium as gym
from safe_rl.runners import OnPolicyRunner, OffPolicyRunner

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.saferl.vecenv_wrapper import SubprocSafeRlWrapper
from agxcave.agxrl.saferl.cli_args import add_saferl_args
import agxcave.agxtasks  # noqa: F401 - task registration

AGENT_ENTRY_POINTS = {
    "ppo": "saferl_cfg_entry_point",
    "sac": "saferl_sac_cfg_entry_point",
}


def add_training_args(parser):
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--algorithm", type=str, default="ppo", choices=["ppo", "sac"],
                        help="RL algorithm to use (default: ppo)")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
    parser.add_argument("--device", type=str, default=None, help="Device for training (cpu/cuda)")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument("--max_iterations", type=int, default=None, help="Max training iterations")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")


def get_task_and_clean_args():
    """Parse CLI args and remove custom args before Hydra processes them."""
    task_name = None
    original_argv = sys.argv.copy()
    cleaned_argv = [sys.argv[0]]

    i = 1
    while i < len(original_argv):
        arg = original_argv[i]
        if arg == "--task" and i + 1 < len(original_argv):
            task_name = original_argv[i + 1]
            i += 2
        elif arg in ["--headless", "--resume"]:
            i += 1
        elif arg in ["--num_envs", "--device", "--max_iterations", "--seed",
                      "--algorithm", "--logger", "--log_project_name", "--run_name",
                      "--experiment_name", "--load_run", "--checkpoint"]:
            if i + 1 < len(original_argv):
                i += 2
            else:
                i += 1
        else:
            cleaned_argv.append(arg)
            i += 1

    sys.argv = cleaned_argv
    return task_name, original_argv


class PolicyObsWrapper(gym.ObservationWrapper):
    """Extract the 'policy' field from a dict-observation environment."""

    def __init__(self, env):
        super().__init__(env)
        policy_space = env.observation_space["policy"]

        if hasattr(policy_space, 'shape') and len(policy_space.shape) > 1:
            from gymnasium.spaces import Box
            flat_size = np.prod(policy_space.shape)
            self.observation_space = Box(
                low=np.full(flat_size, policy_space.low.min()),
                high=np.full(flat_size, policy_space.high.max()),
                shape=(flat_size,),
                dtype=policy_space.dtype
            )
        else:
            self.observation_space = policy_space

    def observation(self, observation):
        policy_obs = observation["policy"]
        if torch.is_tensor(policy_obs):
            policy_obs = policy_obs.squeeze(0)
        return policy_obs


def make_env(rank: int, task: str, env_cfg, seed=None):
    """Create environment for training."""

    def _init():
        env = gym.make(task, cfg=env_cfg)
        env = PolicyObsWrapper(env)
        if seed is not None:
            try:
                env.seed(seed + rank)
            except (AttributeError, NotImplementedError):
                pass
        return env

    return _init


# Parse CLI args before Hydra
parser = argparse.ArgumentParser(description="Train Safe-RL agent.")
add_training_args(parser)
add_saferl_args(parser)
task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])

algorithm = args_cli.algorithm
AGENT = AGENT_ENTRY_POINTS[algorithm]


@hydra_task_config(task_name, AGENT)
def main(env_cfg, agent_cfg):
    """Safe-RL training (PPO or SAC)."""
    print(f"[INFO] Starting Safe-RL {algorithm.upper()} training...")

    mp.set_start_method("spawn", force=True)

    # Apply CLI overrides to env config
    env_cfg.sim.headless = args_cli.headless
    env_cfg.sim.render_mode = None if args_cli.headless else "human"
    env_cfg.sim.device = "cpu"

    # Apply CLI overrides to agent config
    num_envs = args_cli.num_envs or getattr(agent_cfg, 'num_envs', 10)
    agent_cfg.num_envs = num_envs

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    agent_cfg.device = args_cli.device or default_device

    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed

    # Apply saferl-specific CLI overrides (logger, resume, etc.)
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.logger in {"wandb", "neptune"} and args_cli.log_project_name:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.neptune_project = args_cli.log_project_name

    print("[INFO] Configuration:")
    print(f"  - Task: {task_name}")
    print(f"  - Algorithm: {algorithm.upper()}")
    print(f"  - Environments: {num_envs}")
    if hasattr(agent_cfg, 'num_steps_per_env'):
        print(f"  - Steps per env: {agent_cfg.num_steps_per_env}")
    print(f"  - Max iterations: {agent_cfg.max_iterations}")
    print(f"  - Device: {agent_cfg.device}")
    print(f"  - Logger: {agent_cfg.logger}")
    print(f"  - Seed: {agent_cfg.seed}")

    # Create environments
    env_fns = [
        make_env(i, task_name, env_cfg, agent_cfg.seed)
        for i in range(num_envs)
    ]

    clip_actions = getattr(agent_cfg, 'clip_actions', None)
    env = SubprocSafeRlWrapper(env_fns, env_cfg, clip_actions=clip_actions)

    print(f"[INFO] Created {env.num_envs} environments successfully")

    # Setup logging: logs/saferl/<task>/<algorithm>/<timestamp>
    log_root_path = os.path.join("logs", "saferl", task_name, algorithm)
    log_dir = os.path.join(log_root_path, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)

    print(f"[INFO] Logging to: {log_dir}")

    # Select runner based on algorithm
    if algorithm == "sac":
        flat = agent_cfg.to_dict()
        alg = flat["algorithm"].copy()
        # These are runner-level params, not SAC algorithm params
        alg.pop("buffer_size", None)
        alg.pop("learning_starts", None)
        sac_train_cfg = {
            "runner": flat,
            "algorithm": alg,
            "policy": flat["policy"],
        }
        runner = OffPolicyRunner(
            env, sac_train_cfg, log_dir=log_dir, device=agent_cfg.device
        )
    else:
        runner = OnPolicyRunner(
            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
        )

    if args_cli.resume:
        if not args_cli.load_run:
            raise ValueError("--resume requires --load_run.")
        if args_cli.checkpoint is None:
            raise ValueError("--resume requires --checkpoint.")

        resume_dir = os.path.join("logs", "saferl", task_name, algorithm, args_cli.load_run)
        checkpoint_path = os.path.join(resume_dir, f"model_{args_cli.checkpoint}.pt")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        print(f"[INFO] Resuming from checkpoint: {checkpoint_path}")
        runner.load(checkpoint_path)

    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=True
    )

    env.close()
    print(f"[INFO] Training completed! Logs saved to: {log_dir}")


if __name__ == "__main__":
    main()
