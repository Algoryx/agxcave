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

from agxcave.agxenvs.sim.simulation_context import ExitException

import agx
from agxPythonModules.utils.environment import simulation, application
from agxPythonModules.utils.callbacks import KeyboardCallback as kc
from agxcave.agxenvs.ui.command_control_cfg import KeyboardCommandControlCfg
from agxcave.agxenvs.scene.scene_decorator import StepContext


logger = logging.getLogger(__name__)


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

    def step(self, action):

        if application() is not None:
            if application().done():
                raise ExitException("*** User has closed the application.")
        else:
            raise ExitException("*** ExampleApplication must exist for KeyBoardListenerWrapper exists.")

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

        return (
            self.prev_obs,
            self.prev_reward,
            self.prev_done or self.should_reset,
            self.prev_truncated or self.should_reset,
            self.prev_info,
        )

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        r = super().reset(seed=seed, options=options)
        self.should_reset = False
        return r


class KeyboardCommandControlWrapper(gym.Wrapper):
    """Keyboard control of a command term while a policy still provides actions."""

    def __init__(self, env: gym.Env, cfg: KeyboardCommandControlCfg):
        super().__init__(env)
        self.cfg = cfg

        command_manager = self.get_wrapper_attr("command_manager")
        initial_command = command_manager.get_command(cfg.command_term_name)

        self.current_command = initial_command.detach().clone().to(dtype=torch.float32).cpu()
        self._command_dirty = True
        self._install_scene_overlay_hook()

        for mapping_name, mapping_cfg in cfg.command_mappings.items():
            self._bind_command_mapping(mapping_name, mapping_cfg)

        kc.bind(
            name=f"Reset command: {cfg.command_term_name}",
            key=cfg.reset_key,
            mode=kc.Mode.NATIVE,
            callback=self._on_reset_command,
        )

    def _install_scene_overlay_hook(self):
        """Inject command-play lines into the normal SceneDecorator HUD pass."""
        try:
            scene = self.get_wrapper_attr("scene")
        except AttributeError:
            return

        scene_decorator = getattr(scene, "scene_decorator", None)
        if scene_decorator is None or getattr(scene_decorator, "_command_play_hooked", False):
            return

        # Keep command-play readable over bright backgrounds.
        scene_decorator.c_info = agx.Vec4f(0.0, 0.0, 0.0, 1.0)

        original_on_context = scene_decorator.on_context

        def _wrapped_on_context(ctx):
            # SceneDecorator only exposes row-based text placement, so indent the
            # command block to keep the left side free for AGXViewer metrics.
            info_lines = [f"{' ' * 70}{line}" for line in self._build_info_lines()]
            merged_info = list(ctx.info) if ctx.info else []
            if merged_info:
                merged_info.append("")
            merged_info.extend(info_lines)

            patched_ctx = StepContext(
                actions=ctx.actions,
                observations=ctx.observations,
                rewards=ctx.rewards,
                info=merged_info,
            )
            return original_on_context(patched_ctx)

        scene_decorator.on_context = _wrapped_on_context
        scene_decorator._command_play_hooked = True


    def _bind_command_mapping(
        self,
        mapping_name: str,
        mapping_cfg: KeyboardCommandControlCfg.CommandKeyMappingCfg,
    ):
        kc.bind(
            name=f"{mapping_name}+",
            key=mapping_cfg.key_positive,
            mode=kc.Mode.NATIVE,
            callback=self._make_adjust_callback(
                index=mapping_cfg.index,
                delta=+mapping_cfg.increment,
                min_value=mapping_cfg.min_value,
                max_value=mapping_cfg.max_value,
            ),
        )
        kc.bind(
            name=f"{mapping_name}-",
            key=mapping_cfg.key_negative,
            mode=kc.Mode.NATIVE,
            callback=self._make_adjust_callback(
                index=mapping_cfg.index,
                delta=-mapping_cfg.increment,
                min_value=mapping_cfg.min_value,
                max_value=mapping_cfg.max_value,
            ),
        )

    def _make_adjust_callback(self, index: int, delta: float, min_value: float, max_value: float):
        def _callback(data):
            if not data.down:
                return

            new_value = float(self.current_command[index]) + delta
            new_value = max(min_value, min(max_value, new_value))
            self.current_command[index] = new_value
            self._command_dirty = True

        return _callback

    def _on_reset_command(self, data):
        if not data.down:
            return
        self.current_command.zero_()
        self._command_dirty = True

    def _push_command_into_env(self):
        set_command_now = self.get_wrapper_attr("set_command_now")
        queue_command_override = self.get_wrapper_attr("queue_command_override")

        set_command_now(
            self.cfg.command_term_name,
            self.current_command,
            recompute_observation=self._command_dirty,
        )
        queue_command_override(self.cfg.command_term_name, self.current_command)

    def _key_to_label(self, key: str | int) -> str:
        special_keys = {
            kc.KEY_Up: "Up",
            kc.KEY_Down: "Down",
            kc.KEY_Left: "Left",
            kc.KEY_Right: "Right",
            kc.KEY_Page_Up: "PageUp",
            kc.KEY_Page_Down: "PageDown",
        }
        return special_keys.get(key, str(key))

    def _build_info_lines(self) -> list[str]:
        lines = [
            f"KeyboardCommandControl ({self.cfg.command_term_name})",
            "-" * 50,
        ]

        for mapping_name, mapping_cfg in self.cfg.command_mappings.items():
            value = float(self.current_command[mapping_cfg.index])
            pos_key = self._key_to_label(mapping_cfg.key_positive)
            neg_key = self._key_to_label(mapping_cfg.key_negative)

            lines.append(
                f"{mapping_name:<12s} | {pos_key}/{neg_key} | {value:+.2f}"
            )
            lines.append(f"  {mapping_cfg.doc}")

        lines.append("-" * 50)
        lines.append(f"{self._key_to_label(self.cfg.reset_key)}: Reset all commands")
        lines.append("e: Pause")
        lines.append("PageUp: Step once while paused")
        lines.append("n: Reset episode")
        return lines


    def step(self, action):
        self._push_command_into_env()

        obs, reward, done, truncated, info = self.env.step(action)

        if self._command_dirty:
            try:
                obs = self.get_wrapper_attr("obs_buf")
            except AttributeError:
                pass

        info["command_override"] = self.current_command.clone().numpy()
        self._command_dirty = False

        return obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.current_command.zero_()
        self._command_dirty = True
        self._push_command_into_env()

        try:
            obs = self.get_wrapper_attr("obs_buf")
        except AttributeError:
            pass

        info["command_override"] = self.current_command.clone().numpy()
        self._command_dirty = False
        
        return obs, info


class RealtimeWrapper(gym.Wrapper):
    """Synchronize environment stepping to AGX simulation time."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._first_step = True
        self._init_wall_clock_time = time.monotonic()
        self._init_simulation_time: float = simulation().getTimeStamp()
        self._dt: float = simulation().getTimeStep()

    def _reset_reference_time(self):
        self._init_wall_clock_time = time.monotonic()
        self._init_simulation_time: float = simulation().getTimeStamp()
        self._dt: float = simulation().getTimeStep()

    def _wait_until(self, target, guard):
        """
        Python time.sleep has a tendency to oversleep, especially on Windows.
        This is noticeable in simulations with timesteps in the ms range.
        """
        while True:
            remaining = target - time.monotonic()
            if remaining <= 0:
                return remaining
            if remaining > guard:
                time.sleep(remaining - guard)
            else:
                break

        # Spin the remainder to avoid sleep overshoot for small timesteps.
        while time.monotonic() < target:
            pass
        return 0.0

    def step(self, action):
        if self._first_step:
            self._first_step = False
            self._reset_reference_time()

        sim_time_before_step: float = simulation().getTimeStamp()

        # Let wall clock time track simulation time in an absolute way. This can lead to jittery stepping
        # with long sleeps on some timesteps and no sleep on others, but avoids accumulating drift.
        target = self._init_wall_clock_time + (sim_time_before_step - self._init_simulation_time)
        _ = self._wait_until(target, self._dt / 4)

        result = super().step(action)

        # If a wrapped environment renders without stepping the simulation, reset the reference clocks so
        # resuming does not try to catch up by running faster than real time.
        if simulation().getTimeStamp() == sim_time_before_step:
            self._reset_reference_time()

        return result

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        r = super().reset(seed=seed, options=options)
        self._first_step = False
        self._reset_reference_time()
        return r


def optional_realtime_wrapper(env: gym.Env, *, real_time: bool = True) -> gym.Env:
    """Optionally synchronize environment stepping to AGX simulation time."""
    if real_time:
        env = RealtimeWrapper(env)
    return env


class EpisodeStatsWrapper(gym.ObservationWrapper):
    """Wrapper that flattens policy observations and tracks episode stats."""

    def __init__(self, env):
        super().__init__(env)
        policy_space = env.observation_space["policy"]

        # Flatten observation space if needed for SB3 compatibility
        if hasattr(policy_space, "shape") and len(policy_space.shape) > 1:
            from gymnasium.spaces import Box

            flat_size = np.prod(policy_space.shape)
            self.observation_space = Box(
                low=np.full(flat_size, policy_space.low.min()),
                high=np.full(flat_size, policy_space.high.max()),
                shape=(flat_size,),
                dtype=policy_space.dtype,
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
        try:
            reward_manager = self.get_wrapper_attr("reward_manager")
        except AttributeError:
            return

        if reward_manager is None:
            return

        step_dt = self.get_wrapper_attr("step_dt")

        for name, rewards in reward_manager.get_active_iterable_terms():
            if name not in self.episode_reward_components:
                self.episode_reward_components[name] = 0.0
            if rewards:
                self.episode_reward_components[name] += float(rewards[0])

    def _enhance_episode_info(self, info: dict):
        """Add reward component breakdown to episode info after Monitor has created it."""
        episode_time = time.time() - self.episode_start_time

        if "episode" not in info:
            info["episode"] = {}

        info["episode"]["episode_time"] = episode_time
        info["episode"]["total_reward"] = self.episode_reward_sum

        for term_name, total in self.episode_reward_components.items():
            info["episode"][f"reward_{term_name}"] = total

        logger.info(
            f"[ENV-{id(self) % 1000}] Episode completed: reward={self.episode_reward_sum:.2f}, time={episode_time:.2f}s"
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
