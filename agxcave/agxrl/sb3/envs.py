# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment creation utilities for SB3 training."""

from copy import deepcopy

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from agxcave.agxenvs import ManagerBasedEnv, ManagerBasedEnvCfg

from .wrappers import EpisodeStatsWrapper
from .profiler_helper import enable_child_profiler


def create_sb3_env(
    rank: int,
    task_name: str,
    cfg: ManagerBasedEnvCfg,
    seed: int | None = None,
    profile: bool = False,
    agx_args: list[str] | None = None,
    obs_groups: dict | None = None,
    policy: str | None = None,
):
    """Create environment factory function for subprocess vectorization.

    Args:
        rank: Environment rank for seeding
        task_name: Name of the task environment
        cfg: Environment configuration
        seed: Optional agent seed. After construction, initialize worker random
            generators using this seed plus rank. Scene construction uses cfg.seed.
        obs_groups: Optional observation-group selection forwarded to the policy wrapper.
        policy: Optional SB3 policy type used to validate the selected observations.

    Returns:
        Environment factory function
    """

    def _init():
        # Preserve resolved overrides without rerunning task initialization hooks.
        worker_cfg = deepcopy(cfg)
        env = gym.make(task_name, cfg=worker_cfg, agx_args=list(agx_args or []))

        worker_seed = worker_cfg.seed
        if seed is not None:
            worker_seed = seed + rank
            base_env = env.unwrapped
            if not isinstance(base_env, ManagerBasedEnv):
                raise TypeError(f"Expected ManagerBasedEnv for task {task_name}, got {type(base_env).__name__}")
            # Keep worker initialization seed separate from the construction seed.
            # The training CLI queues the same worker seed for the first reset.
            base_env.seed(worker_seed)
        if worker_seed is not None:
            env.action_space.seed(worker_seed)

        # Wrap with Monitor for SB3 episode statistics
        env = Monitor(env)

        env = EpisodeStatsWrapper(env, obs_groups=obs_groups, policy=policy)

        if profile:
            enable_child_profiler("profiles/sb3")

        return env

    return _init
