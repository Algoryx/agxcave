# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment wrappers for SafeRL training."""

import time
import logging
import numpy as np
import torch
import gymnasium as gym

logger = logging.getLogger(__name__)


class EpisodeStatsWrapper(gym.ObservationWrapper):
    """Wrapper that flattens policy observations and tracks episode stats."""

    def __init__(self, env):
        super().__init__(env)
        policy_space = env.observation_space["policy"]

        # Flatten observation space if needed for SafeRL compatibility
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

        # Simple episode tracking
        self._reset_episode_tracking()
        logger.debug(f"EpisodeStatsWrapper created for env {id(self)}")

    def observation(self, observation):
        """Extract and flatten the policy observation."""
        policy_obs = observation["policy"]
        if torch.is_tensor(policy_obs):
            # Keep as tensor for SafeRL, just squeeze batch dimension
            policy_obs = policy_obs.squeeze(0)
        return policy_obs

    def step(self, action):
        """Track episode statistics and process observations."""
        obs, reward, done, truncated, info = self.env.step(action)

        # Track cumulative reward and extract reward components
        self.episode_reward_sum += reward
        self._extract_reward_components()

        # Enhance episode info when episode completes
        if done or truncated:
            self._enhance_episode_info(info)

        return self.observation(obs), reward, done, truncated, info

    def _extract_reward_components(self):
        """Extract individual reward component values for detailed logging."""
        if hasattr(self.env, 'reward_manager') and self.env.reward_manager:
            for term_name in self.env.reward_manager.active_terms:
                if term_name not in self.episode_reward_components:
                    self.episode_reward_components[term_name] = 0.0
                
                # Get current step reward for this term
                try:
                    step_rewards = (
                        self.env.reward_manager.get_active_iterable_terms(0)
                    )
                    for name, rewards in step_rewards:
                        if name == term_name and rewards:
                            self.episode_reward_components[term_name] += (
                                float(rewards[0])
                            )
                except (AttributeError, IndexError):
                    pass  # Skip if reward components not accessible

    def _enhance_episode_info(self, info: dict):
        """Add reward component breakdown to episode info."""
        episode_time = time.time() - self.episode_start_time
        
        enhancement_data = {
            "episode_time": episode_time,
            "total_reward": self.episode_reward_sum,
        }
        
        # Add reward component breakdown
        for term_name, total in self.episode_reward_components.items():
            enhancement_data[f"reward_{term_name}"] = total
        
        # Enhance existing episode data or create new
        if "episode" in info:
            info["episode"].update(enhancement_data)
        else:
            info["episode"] = enhancement_data
        
        logger.info(
            f"[ENV-{id(self)%1000}] Episode completed: "
            f"reward={self.episode_reward_sum:.2f}, time={episode_time:.2f}s"
        )
        self._reset_episode_tracking()

    def _reset_episode_tracking(self):
        """Reset episode tracking variables."""
        self.episode_reward_sum = 0.0
        self.episode_start_time = time.time()
        self.episode_reward_components = {}

    def reset(self, **kwargs):
        """Reset environment and episode tracking."""
        obs, info = self.env.reset(**kwargs)
        self._reset_episode_tracking()
        return self.observation(obs), info