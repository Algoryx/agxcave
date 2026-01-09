# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment wrappers for SB3 training."""

import time
import logging
from typing import Optional, Any, Dict
import numpy as np
import torch
import gymnasium as gym

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv

import agx
from agxPythonModules.utils.environment import simulation, application
from agxPythonModules.utils.callbacks import KeyboardCallback as kc

logger = logging.getLogger(__name__)


class ExitException(Exception):
    def __init__(self, msg):
        super().__init__(msg)


class KeyBoardListenerWrapper(gym.Wrapper):
    """
    Adds a GuiEventListener to existing ExampleApplication instance in
    the environment that listens to these keyboard events:

    e: Pauses the stepping. Do not step the simuation. But continue to render.

    n: Resets the environment now.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        kc.bind(
            name="toggle stepping",
            key="e",
            mode=kc.Mode.NATIVE,
            callback=self._on_toggle_stepping,
        )
        kc.bind(name="RESET", key="n", mode=kc.Mode.NATIVE, callback=self._on_reset)
        kc.bind(name="Step once", key=kc.KEY_Page_Up, mode=kc.Mode.NATIVE, callback=self._on_toggle_step_once)

        self.environment_stepping_enabled = True
        self.step_once = False
        # obs, reward, done, info
        self.prev_obs = None
        self.prev_reward = None
        self.prev_done = None
        self.prev_truncated = None
        self.prev_info = None

        self.should_reset = False
        self._timer = agx.HighAccuracyTimer(True)

        self._init_wall_clock_time = time.monotonic()
        self._init_simulation_time = simulation().getTimeStamp()
        self._first_step = True
        self._dt = simulation().getTimeStep()

    def _on_toggle_stepping(self, data):
        if data.down:
            self.environment_stepping_enabled = not self.environment_stepping_enabled
            self.prev_reward = 0

    def _on_toggle_step_once(self, data):
        if data.down:
            self.step_once = True
            self.prev_reward = 0

    def _on_reset(self, data):
        if data.down:
            self.should_reset = True

    def _wait_until(self, target, guard):
        '''
        python time.sleep have a tendency to oversleep. Escpcially on windows.
        This will be more noticably in simulation with timesteps in ms range.
        This tries to mitigate the oversleep by sleeping 0 in while loop when the remaining
        time to sleep is small.
        '''
        while True:
            remaining = target - time.monotonic()
            if remaining <= 0:
                return remaining
            if remaining > guard:
                time.sleep(remaining - guard)
            else:
                break

        # just spin the reminder of the time. This is bad practice. But python and windows are also
        # bad at sleeping so...
        while time.monotonic() < target:
            pass
        return 0.0


    def step(self, action):

        if application() is not None:
            if application().done():
                raise ExitException("*** User has closed the application.")
        else:
            raise ExitException(
                "*** ExampleApplication must exist for KeyBoardListenerWrapper exists."
            )

        if self._first_step:
            self._first_step = False
            self._init_wall_clock_time = time.monotonic()
            self._init_simulation_time = simulation().getTimeStamp()

        # Let the wall clock time track the simulation time in an absolute way.
        # This can lead to jittering stepping with sleeping long some timesteps and then not sleeping at all
        # for other timesteps. Seems to work fine though.
        target = self._init_wall_clock_time + (simulation().getTimeStamp() - self._init_simulation_time)
        _ = self._wait_until(target, self._dt / 4)

        # enter here if stepping is enabled. This may or may not render depending on the rendering interval
        if self.environment_stepping_enabled or self.step_once:
            (
                self.prev_obs,
                self.prev_reward,
                self.prev_done,
                self.prev_truncated,
                self.prev_info,
            ) = super().step(action)
            self.step_once = False
        # enter here if simulation is paused. This always renders since we want the graphics to stay interactive.
        else:
            application().executeOneStepWithGraphics(self._timer)
            self.prev_reward = 0
            # Reset the reference timers while paused.
            self._init_wall_clock_time = time.monotonic()
            self._init_simulation_time = simulation().getTimeStamp()

        return (
            self.prev_obs,
            self.prev_reward,
            self.prev_done or self.should_reset,
            self.prev_truncated or self.should_reset,
            self.prev_info,
        )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ):
        print(f"simulation time: {simulation().getTimeStamp() - self._init_simulation_time}")
        print(f"wall clock time: {time.monotonic() - self._init_wall_clock_time}")
        r = super().reset(seed=seed, options=options)
        self.should_reset = False

        self._first_step = False
        self._init_simulation_time = simulation().getTimeStamp()
        self._init_wall_clock_time = time.monotonic()
        return r


class EpisodeStatsWrapper(gym.ObservationWrapper):
    """Wrapper that flattens policy observations and tracks episode stats."""

    def __init__(self, env):
        super().__init__(env)
        policy_space = env.observation_space["policy"]

        # Flatten observation space if needed for SB3 compatibility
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
            policy_obs = policy_obs.squeeze(0).cpu().numpy()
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
