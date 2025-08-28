# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment creation utilities for SB3 training."""

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from .wrappers import EpisodeStatsWrapper


def create_sb3_env(rank: int, task_name: str, cfg, seed: int | None = None):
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
        env = gym.make(task_name, cfg=cfg)
        env = EpisodeStatsWrapper(env)
        
        # Wrap with Monitor for SB3 episode statistics
        env = Monitor(env)
        
        if seed is not None:
            try:
                env.seed(seed + rank)
            except (AttributeError, NotImplementedError):
                pass
        
        return env
    
    return _init