# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Vectorized environment wrapper for SB3 training."""

import logging

import gymnasium as gym
import numpy as np
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

logger = logging.getLogger(__name__)


class Sb3VecEnvWrapper:
    """Wrapper for creating and configuring SB3 vectorized environments."""

    @staticmethod
    def create_vec_env(env_fns, agent_cfg: dict, normalize_obs: bool | None = None):
        """Create vectorized environment with optional normalization.

        Args:
            env_fns: List of environment factory functions
            agent_cfg: Agent configuration dictionary
            normalize_obs: Whether to use VecNormalize wrapper (overrides config if provided)

        Returns:
            Configured vectorized environment
        """
        # Create subprocess vectorized environment
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")

        # Add observation and reward normalization if enabled
        use_normalize = normalize_obs if normalize_obs is not None else agent_cfg.get("normalize_obs", False)
        if use_normalize:
            logger.info("Wrapping environment with VecNormalize...")
            norm_obs_keys = None
            if isinstance(vec_env.observation_space, gym.spaces.Dict):
                norm_obs_keys = agent_cfg.get("norm_obs_keys")
                if norm_obs_keys is None:
                    norm_obs_keys = [
                        key
                        for key, space in vec_env.observation_space.spaces.items()
                        if not is_image_space(space, check_channels=True, normalized_image=True)
                        and space.dtype != np.bool_
                    ]
            vec_env = VecNormalize(
                vec_env,
                training=True,
                norm_obs=not (
                    isinstance(vec_env.observation_space, gym.spaces.Box) and agent_cfg.get("policy") == "CnnPolicy"
                ),
                norm_reward=agent_cfg.get("normalize_rewards", True),
                clip_obs=agent_cfg.get("clip_obs", 10.0),
                clip_reward=agent_cfg.get("clip_rewards", 10.0),
                gamma=agent_cfg["gamma"],
                norm_obs_keys=norm_obs_keys,
            )

        return vec_env
