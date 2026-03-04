# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
import torch
import numpy as np

from safe_rl.env import VecEnv
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv


class SubprocSafeRlWrapper(VecEnv):
    """Optimized Safe-RL wrapper using subprocess vectorization."""

    def __init__(self, env_fns, cfg=None, clip_actions=None, use_subproc=True):
        """Initialize with environment factory functions.

        Args:
            env_fns: List of callables that create environments.
            cfg: Environment configuration.
            clip_actions: Optional action clipping value.
            use_subproc: If True, use SubprocVecEnv (multiprocessing). If False,
                use DummyVecEnv (single process). DummyVecEnv is more robust when
                the environment cannot be pickled across processes (e.g. AGX).
        """
        self.clip_actions = clip_actions
        self._cfg = cfg
        if use_subproc:
            self.sb3_vec_env = SubprocVecEnv(env_fns, start_method="spawn")
        else:
            self.sb3_vec_env = DummyVecEnv(env_fns)

        # RSL-RL required attributes
        self.num_envs = self.sb3_vec_env.num_envs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_episode_length = 1000

        # Get dimensions from environment spaces
        obs_space = self.sb3_vec_env.observation_space
        action_space = self.sb3_vec_env.action_space

        if hasattr(obs_space, 'shape'):
            self.num_obs = obs_space.shape[0]
        else:
            self.num_obs = gym.spaces.flatdim(obs_space)

        if hasattr(action_space, 'shape'):
            self.num_actions = action_space.shape[0]
        else:
            self.num_actions = gym.spaces.flatdim(action_space)

        self.num_privileged_obs = 0

        # Create required buffers
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.reset_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )

        # Initialize
        self._last_obs = None
        self._print_manager_details()
        self.reset()

    def reset(self):
        obs = self.sb3_vec_env.reset()
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, device=self.device, dtype=torch.float32)

        self.episode_length_buf.fill_(0)
        self.reset_buf.fill_(False)
        self._last_obs = obs

        return obs, {"observations": {"policy": obs}}

    def step(self, actions):
        # Convert actions to numpy for SubprocVecEnv
        if isinstance(actions, torch.Tensor):
            actions_np = actions.cpu().numpy()
        else:
            actions_np = np.array(actions)

        # Clip actions if specified
        if self.clip_actions is not None:
            actions_np = np.clip(
                actions_np, -self.clip_actions, self.clip_actions
            )

        # Step environments
        obs, rewards, dones, infos = self.sb3_vec_env.step(actions_np)
        # Convert to tensors
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, device=self.device, dtype=torch.float32)

        rewards_tensor = torch.tensor(
            rewards, device=self.device, dtype=torch.float32
        )
        dones_tensor = torch.tensor(
            dones, device=self.device, dtype=torch.long
        )

        # Update buffers
        self.episode_length_buf += 1
        self.reset_buf = dones_tensor.bool()

        # Reset episode lengths for done environments (SB3 auto-resets)
        self.episode_length_buf[self.reset_buf] = 0

        # Prepare extras
        extras = {"observations": {"policy": obs}}

        # Handle timeouts and collect episode log data from done envs
        timeouts = []
        log_data = {}
        for info in infos:
            if not isinstance(info, dict):
                timeouts.append(False)
                continue

            timeouts.append(info.get("TimeLimit.truncated", False))

            # Collect episode-level info from environments that are done
            env_extras = info.get("extras", {})
            if env_extras.get("terminated", False) or env_extras.get("truncated", False):
                for key, value in env_extras.items():
                    if isinstance(value, (int, float, bool)):
                        if key not in log_data:
                            log_data[key] = []
                        log_data[key].append(float(value))

        extras["time_outs"] = torch.tensor(
            timeouts, device=self.device, dtype=torch.bool
        )

        # Aggregate episode log data (mean across done envs) for the runner
        if log_data:
            aggregated = {}
            for key, values in log_data.items():
                aggregated[key] = torch.tensor(values, dtype=torch.float32).mean()
            extras["log"] = aggregated

        self._last_obs = obs

        return obs, rewards_tensor, dones_tensor, extras

    def get_observations(self):
        if self._last_obs is not None:
            return self._last_obs, {"observations": {"policy": self._last_obs}}
        else:
            return self.reset()

    def close(self):
        return self.sb3_vec_env.close()

    def seed(self, seed: int = -1):
        return seed

    def __str__(self):
        """Return the wrapper name and the env representation string."""
        return f"<{type(self).__name__}{self.sb3_vec_env}>"

    def __repr__(self):
        """Returns the string representation of the wrapper."""
        return str(self)

    @classmethod
    def class_name(cls) -> str:
        """Return the class name of the wrapper."""
        return cls.__name__

    @property
    def render_mode(self) -> str | None:
        """Return the render mode."""
        return getattr(self.sb3_vec_env, 'render_mode', None)

    @property
    def observation_space(self) -> gym.Space:
        """Return the observation space."""
        return self.sb3_vec_env.observation_space

    @property
    def action_space(self) -> gym.Space:
        """Return the action space."""
        return self.sb3_vec_env.action_space

    @property
    def cfg(self):
        """Return the configuration."""
        return self._cfg

    # SB3-compatible passthroughs -------------------------------------
    def get_attr(self, attr_name, indices=None):
        """Return attribute from subprocess envs (SB3 API)."""
        return self.sb3_vec_env.get_attr(attr_name, indices=indices)

    def set_attr(self, attr_name, values, indices=None):
        """Set attribute on subprocess envs (SB3 API)."""
        return self.sb3_vec_env.set_attr(attr_name, values, indices=indices)

    def env_method(
        self,
        method_name,
        *method_args,
        indices=None,
        **method_kwargs,
    ):
        """Call method on subprocess envs (SB3 API)."""
        return self.sb3_vec_env.env_method(
            method_name, *method_args, indices=indices, **method_kwargs
        )

    def _print_manager_details(self):
        """Fetch printable manager summaries from worker 0 and display them.

        Uses a picklable list of strings to avoid sending AGX/Swig objects
        across process boundaries.
        """
        try:
            summaries_list = self.sb3_vec_env.env_method(
                "get_manager_summaries", indices=[0]
            )
        except Exception:
            summaries_list = []

        # env_method returns a list of results for each index; for indices=[0]
        # it is a one-element list containing the returned list[str].
        if isinstance(summaries_list, list) and len(summaries_list) > 0:
            summaries = summaries_list[0]
            if isinstance(summaries, list):
                for line in summaries:
                    print(f"\n{line}")
