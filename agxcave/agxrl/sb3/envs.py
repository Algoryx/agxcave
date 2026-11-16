# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment creation utilities for SB3 training."""

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from agxcave.agxenvs import ManagerBasedEnv

from .wrappers import EpisodeStatsWrapper
from .profiler_helper import enable_child_profiler


def create_sb3_env(
    rank: int,
    task_name: str,
    cfg,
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
        seed: Random seed (optional)

    Returns:
        Environment factory function
    """

    def _init():
        env = gym.make(task_name, cfg=cfg, agx_args=list(agx_args or []))

        # Wrap with Monitor for SB3 episode statistics
        env = Monitor(env)

        env = EpisodeStatsWrapper(env, obs_groups=obs_groups, policy=policy)

        if profile:
            enable_child_profiler("profiles/sb3")

        if seed is not None:
            base_env = env.unwrapped
            if not isinstance(base_env, ManagerBasedEnv):
                raise TypeError(f"Expected ManagerBasedEnv for task {task_name}, got {type(base_env).__name__}")
            base_env.seed(seed + rank)

        return env

    return _init
