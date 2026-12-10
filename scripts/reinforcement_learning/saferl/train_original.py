# Karam Daaboul | daaboul@fzi.de

"""Optimized Safe-RL training script for AGX Cave environments."""

import os
import torch
import numpy as np
import gymnasium as gym
from datetime import datetime
import multiprocessing as mp
from typing import cast

# NOTE: Keep this import error until root cause is decided and handled
from rsl_rl.runners import OnPolicyRunner

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxrl.saferl.vecenv_wrapper import SubprocSafeRlWrapper
import agxcave.agxtasks  # noqa: F401 - register tasks

# Constants
TASK = "agxcave/Rock-Capturing-v0"
AGENT = "saferl_cfg_entry_point"


class PolicyObsWrapper(gym.ObservationWrapper):
    """Extract the 'policy' field from a dict-observation environment."""

    def __init__(self, env):
        super().__init__(env)
        policy_space = cast(gym.spaces.Box, cast(gym.spaces.Dict, env.observation_space)["policy"])

        if hasattr(policy_space, "shape") and len(policy_space.shape) > 1:
            from gymnasium.spaces import Box

            flat_size = int(np.prod(policy_space.shape))
            self.observation_space = Box(
                low=np.full(flat_size, policy_space.low.min()),
                high=np.full(flat_size, policy_space.high.max()),
                shape=(flat_size,),
                dtype=policy_space.dtype.type,
            )
        else:
            self.observation_space = policy_space

    def observation(self, observation):
        policy_obs = observation["policy"]
        if torch.is_tensor(policy_obs):
            policy_obs = policy_obs.squeeze(0)  # .cpu().numpy()
        return policy_obs


def make_env(rank: int, task: str, env_cfg, seed=None):
    """Create optimized environment for training."""

    def _init():
        # Create environment with optimized config
        env = gym.make(task, cfg=env_cfg)
        env = PolicyObsWrapper(env)

        # Set seed if provided
        if seed is not None:
            try:
                cast(ManagerBasedEnv, env.unwrapped).seed(seed + rank)
            except (AttributeError, NotImplementedError):
                pass

        return env

    return _init


@hydra_task_config(TASK, AGENT)
def main(env_cfg, agent_cfg):
    """Optimized RSL-RL training with fast collection."""
    print("[INFO] Starting optimized RSL-RL training...")

    # ========================================
    # PERFORMANCE OPTIMIZATIONS
    # ========================================

    # 1. AGX Simulation optimizations
    env_cfg.sim.headless = True
    env_cfg.sim.device = "cpu"
    env_cfg.sim.dt = 1.0 / 60.0  # Faster timestep (was probably 1/240)
    env_cfg.decimation = 2  # Higher decimation for faster collection

    # 2. RSL-RL collection optimizations
    # Use default values or values from agent_cfg
    num_envs = getattr(agent_cfg, "num_envs", 18)
    agent_cfg.num_steps_per_env = getattr(agent_cfg, "num_steps_per_env", 24)
    agent_cfg.max_iterations = getattr(agent_cfg, "max_iterations", 500)
    agent_cfg.device = getattr(agent_cfg, "device", "cuda")
    agent_cfg.seed = getattr(agent_cfg, "seed", 42)

    # 3. Set multiprocessing method
    mp.set_start_method("spawn", force=True)

    print("[INFO] Configuration:")
    print(f"  - Environments: {num_envs}")
    print(f"  - Steps per env: {agent_cfg.num_steps_per_env}")
    print(f"  - Total steps per iteration: {agent_cfg.num_steps_per_env * num_envs}")
    print(f"  - Simulation dt: {env_cfg.sim.dt}")
    print(f"  - Decimation: {env_cfg.decimation}")
    print(f"  - Max iterations: {agent_cfg.max_iterations}")
    print(f"  - Device: {agent_cfg.device}")
    print(f"  - Seed: {agent_cfg.seed}")

    # ========================================
    # CREATE ENVIRONMENTS
    # ========================================

    # Create environment factory functions (like your working SB3 code)
    env_fns = [make_env(i, TASK, env_cfg, agent_cfg.seed) for i in range(num_envs)]

    # Use fast subprocess-based wrapper
    clip_actions = getattr(agent_cfg, "clip_actions", None)
    env = SubprocSafeRlWrapper(env_fns, env_cfg, clip_actions=clip_actions)

    print(f"[INFO] Created {env.num_envs} environments successfully")

    # ========================================
    # TRAINING SETUP
    # ========================================

    # Setup logging
    log_root_path = os.path.join("logs", "saferl", agent_cfg.experiment_name)
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(log_root_path, log_dir)
    os.makedirs(log_dir, exist_ok=True)

    print(f"[INFO] Logging to: {log_dir}")

    # ========================================
    # START TRAINING
    # ========================================

    print("[INFO] Starting RSL-RL training...")
    expected_speed = agent_cfg.num_steps_per_env * num_envs / 5
    print(f"[INFO] Expected collection speed: ~{expected_speed:.0f} steps/s")

    # Create runner and start training
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # Cleanup
    env.close()
    print(f"[INFO] Training completed! Logs saved to: {log_dir}")


if __name__ == "__main__":
    main()
