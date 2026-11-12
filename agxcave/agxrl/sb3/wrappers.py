# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment wrappers for SB3 training."""

import logging
import time
from typing import Any, Dict, Literal, Optional, SupportsFloat, cast

import agx
import agxOSG
import gymnasium as gym
import numpy as np
import torch
from agxPythonModules.utils.callbacks import KeyboardCallback as kc
from agxPythonModules.utils.environment import application

from agxcave.agxenvs.scene.scene_decorator import StepContext
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxenvs.ui.command_control_cfg import JoystickCommandControlCfg, KeyboardCommandControlCfg
from agxcave.agxenvs.ui.teleoperation.joystick.control import Joystick
from agxcave.agxenvs.ui.viewer import Viewer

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
        self.prev_info: dict[str, Any] = {}

        self.should_reset = False
        self._timer = agx.HighAccuracyTimer(True)

    def _on_toggle_stepping(self, data):
        if data.down:
            self.toggle_stepping()

    def _on_toggle_step_once(self, data):
        if data.down:
            self.request_single_step()

    def _on_reset(self, data):
        if data.down:
            self.request_reset()

    def toggle_stepping(self) -> None:
        """Toggle simulation stepping while retaining an interactive viewer."""
        self.environment_stepping_enabled = not self.environment_stepping_enabled
        self.prev_reward = 0

    def request_single_step(self) -> None:
        """Request one simulation step when stepping is paused."""
        self.step_once = True
        self.prev_reward = 0

    def request_reset(self) -> None:
        """End the current episode at the next environment step."""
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
        self.prev_obs, self.prev_info = super().reset(seed=seed, options=options)
        self.prev_reward = 0
        self.prev_done = False
        self.prev_truncated = False
        self.should_reset = False
        return self.prev_obs, self.prev_info


class CommandControlWrapper(gym.Wrapper):
    """Stateful manual control of a command term while a policy provides actions."""

    def __init__(self, env: gym.Env, cfg: KeyboardCommandControlCfg | JoystickCommandControlCfg):
        super().__init__(env)
        self.cfg = cfg

        self._command_manager = self.get_wrapper_attr("command_manager")
        initial_command = self._command_manager.get_command(cfg.command_term_name)

        self.current_command = initial_command.detach().clone().to(dtype=torch.float32).cpu()
        self._install_scene_overlay_hook()

    def _build_info_lines(self) -> list[str]:
        """Return HUD lines supplied by a concrete command-control device."""
        raise NotImplementedError

    def _install_scene_overlay_hook(self):
        """Inject command-control lines into the normal SceneDecorator HUD pass."""
        try:
            scene = self.get_wrapper_attr("scene")
        except AttributeError:
            return

        scene_decorator = scene.scene_decorator
        if scene_decorator is None or getattr(scene_decorator, "_command_control_hooked", False):
            return

        # Keep command control readable over bright backgrounds.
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
        scene_decorator._command_control_hooked = True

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

        return _callback

    def _on_reset_command(self, data):
        if not data.down:
            return
        self.current_command.zero_()

    def _set_command_override(self) -> None:
        self._command_manager.set_override(self.cfg.command_term_name, self.current_command)

    def _before_step(self) -> None:
        """Update the persistent command immediately before an environment step."""

    def step(self, action):
        self._before_step()
        self._set_command_override()

        obs, reward, done, truncated, info = self.env.step(action)

        info["command_override"] = self.current_command.clone().numpy()

        return obs, reward, done, truncated, info

    def reset(self, **kwargs):
        self.current_command.zero_()
        self._set_command_override()
        obs, info = self.env.reset(**kwargs)

        info["command_override"] = self.current_command.clone().numpy()
        return obs, info


class KeyboardCommandControlWrapper(CommandControlWrapper):
    """Keyboard control of a command term while a policy still provides actions."""

    cfg: KeyboardCommandControlCfg

    def __init__(self, env: gym.Env, cfg: KeyboardCommandControlCfg):
        super().__init__(env, cfg)

        for mapping_name, mapping_cfg in cfg.command_mappings.items():
            self._bind_command_mapping(mapping_name, mapping_cfg)

        kc.bind(
            name=f"Reset command: {cfg.command_term_name}",
            key=cfg.reset_key,
            mode=kc.Mode.NATIVE,
            callback=self._on_reset_command,
        )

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
            f"Keyboard command control ({self.cfg.command_term_name})",
            "-" * 50,
        ]

        for mapping_name, mapping_cfg in self.cfg.command_mappings.items():
            value = float(self.current_command[mapping_cfg.index])
            pos_key = self._key_to_label(mapping_cfg.key_positive)
            neg_key = self._key_to_label(mapping_cfg.key_negative)

            lines.append(f"{mapping_name:<12s} | {pos_key}/{neg_key} | {value:+.2f}")
            lines.append(f"  {mapping_cfg.doc}")

        lines.append("-" * 50)
        lines.append(f"{self._key_to_label(self.cfg.reset_key)}: Reset all commands")
        lines.append("e: Pause")
        lines.append("PageUp: Step once while paused")
        lines.append("n: Reset episode")
        return lines


class JoystickCommandControlWrapper(CommandControlWrapper):
    """Direct joystick control of a command term while a policy provides actions."""

    cfg: JoystickCommandControlCfg

    def __init__(self, env: gym.Env, cfg: JoystickCommandControlCfg):
        super().__init__(env, cfg)
        self._joystick = Joystick(fallback_input_map=cfg.fallback_input_map)
        for mapping_cfg in cfg.command_mappings.values():
            if isinstance(mapping_cfg, JoystickCommandControlCfg.CommandAxisMappingCfg):
                self._joystick.reserve_analog(mapping_cfg.axis, cfg.joystick_naming_convention)
            elif isinstance(mapping_cfg, JoystickCommandControlCfg.CommandTriggerMappingCfg):
                self._joystick.reserve_analog(mapping_cfg.trigger_positive, cfg.joystick_naming_convention)
                self._joystick.reserve_analog(mapping_cfg.trigger_negative, cfg.joystick_naming_convention)
            else:
                raise TypeError(f"Unsupported joystick command mapping: {type(mapping_cfg)!r}")
        self._joystick.reserve_button(cfg.reset_button, cfg.joystick_naming_convention)

    @property
    def joystick(self) -> Joystick:
        """Joystick shared with the outer play-control wrapper."""
        return self._joystick

    def _before_step(self) -> None:
        import pygame

        pygame.event.pump()

        reset_pressed = self._joystick.read_button(self.cfg.reset_button)
        if reset_pressed:
            self.current_command.zero_()
            return

        for mapping_cfg in self.cfg.command_mappings.values():
            if isinstance(mapping_cfg, JoystickCommandControlCfg.CommandAxisMappingCfg):
                input_value = self._joystick.read_thumbstick(mapping_cfg.axis)
                if abs(input_value) < mapping_cfg.deadzone:
                    input_value = 0.0
                if mapping_cfg.is_inverted:
                    input_value = -input_value
            elif isinstance(mapping_cfg, JoystickCommandControlCfg.CommandTriggerMappingCfg):
                input_value = self._joystick.read_trigger(mapping_cfg.trigger_positive)
                input_value -= self._joystick.read_trigger(mapping_cfg.trigger_negative)
                if abs(input_value) < mapping_cfg.deadzone:
                    input_value = 0.0
            else:
                raise TypeError(f"Unsupported joystick command mapping: {type(mapping_cfg)!r}")

            if input_value >= 0.0:
                value = input_value * mapping_cfg.max_value
            else:
                value = input_value * -mapping_cfg.min_value
            self.current_command[mapping_cfg.index] = value

    def _build_info_lines(self) -> list[str]:
        lines = [
            f"Joystick command control ({self.cfg.command_term_name})",
            "-" * 50,
        ]
        for mapping_name, mapping_cfg in self.cfg.command_mappings.items():
            value = float(self.current_command[mapping_cfg.index])
            if isinstance(mapping_cfg, JoystickCommandControlCfg.CommandAxisMappingCfg):
                control_name = mapping_cfg.axis.get_name(self.cfg.joystick_naming_convention)
            elif isinstance(mapping_cfg, JoystickCommandControlCfg.CommandTriggerMappingCfg):
                positive = mapping_cfg.trigger_positive.get_name(self.cfg.joystick_naming_convention)
                negative = mapping_cfg.trigger_negative.get_name(self.cfg.joystick_naming_convention)
                control_name = f"{positive}/{negative}"
            else:
                raise TypeError(f"Unsupported joystick command mapping: {type(mapping_cfg)!r}")
            lines.append(f"{mapping_name:<12s} | {control_name} | {value:+.2f}")
            lines.append(f"  {mapping_cfg.doc}")

        lines.extend(
            [
                "-" * 50,
                "R3: Orbit camera",
                "D-pad Up/Down: Zoom camera in/out",
                "Cross/A: Reset all commands",
                "Create/View: Start new episode",
                "Square/X: Pause/continue",
                "Triangle/Y: Step once while paused",
                "Options/Menu: Close simulation",
            ]
        )
        return lines


class _JoystickCameraListener(agxOSG.ExampleApplicationListener):
    """Apply joystick camera input on graphics frames, including while paused."""

    def __init__(self, joystick: Joystick, viewer: Viewer, cfg: JoystickCommandControlCfg.CameraControlCfg):
        super().__init__()
        self._joystick: Joystick | None = joystick
        self._viewer: Viewer | None = viewer
        self._cfg = cfg
        self._last_update = time.monotonic()

    def preFrame(self, app: agxOSG.ExampleApplication) -> None:
        joystick = self._joystick
        viewer = self._viewer
        if joystick is None or viewer is None:
            return

        now = time.monotonic()
        elapsed = now - self._last_update
        # Cap updates at 120 Hz; a 60 Hz cap would drop vsync frames that
        # arrive slightly early and make the camera stutter.
        if elapsed < 1.0 / 120.0:
            return
        self._last_update = now
        dt = min(elapsed, 0.05)

        import pygame

        pygame.event.pump()
        yaw = joystick.read_thumbstick(self._cfg.orbit_yaw_axis)
        pitch = joystick.read_thumbstick(self._cfg.orbit_pitch_axis)
        if abs(yaw) < self._cfg.deadzone:
            yaw = 0.0
        if abs(pitch) < self._cfg.deadzone:
            pitch = 0.0
        if self._cfg.is_yaw_inverted:
            yaw = -yaw
        if self._cfg.is_pitch_inverted:
            pitch = -pitch
        zoom = joystick.read_hat(self._cfg.zoom_hat_axis)

        viewer.apply_orbit_camera_delta(
            yaw_delta=yaw * self._cfg.orbit_rate * dt,
            pitch_delta=pitch * self._cfg.orbit_rate * dt,
            zoom_delta=zoom * self._cfg.zoom_rate * dt,
            dt=dt,
        )

    def close(self) -> None:
        self._joystick = None
        self._viewer = None


class JoystickPlayControlWrapper(gym.Wrapper):
    """Map reserved and viewer controls from a joystick to policy playback."""

    def __init__(self, env: KeyBoardListenerWrapper, cfg: JoystickCommandControlCfg):
        super().__init__(env)
        self.cfg = cfg
        self._keyboard_listener = env
        self._joystick: Joystick = self.get_wrapper_attr("joystick")
        self._joystick.reserve_button(cfg.pause_button, cfg.joystick_naming_convention)
        self._joystick.reserve_button(cfg.single_step_button, cfg.joystick_naming_convention)
        self._previous_button_states = {
            cfg.pause_button: False,
            cfg.single_step_button: False,
        }
        self._camera_listener: _JoystickCameraListener | None = None
        if cfg.camera_control is not None:
            self._joystick.reserve_analog(cfg.camera_control.orbit_yaw_axis, cfg.joystick_naming_convention)
            self._joystick.reserve_analog(cfg.camera_control.orbit_pitch_axis, cfg.joystick_naming_convention)
            self._joystick.reserve_hat(cfg.camera_control.zoom_hat_axis)
            viewer = cast(Viewer | None, self.get_wrapper_attr("viewer"))
            if viewer is None:
                raise RuntimeError("Joystick camera control requires a configured viewer.")
            if viewer.camera_mode != "orbit":
                raise RuntimeError("Joystick camera control requires an orbit camera.")
            self._camera_listener = _JoystickCameraListener(self._joystick, viewer, cfg.camera_control)
            application().addListener(self._camera_listener)

    def close(self) -> None:
        if self._camera_listener is not None:
            self._camera_listener.close()
            self._camera_listener = None
        super().close()

    def _button_pressed(self, button) -> bool:
        is_pressed = self._joystick.read_button(button)
        was_pressed = self._previous_button_states[button]
        self._previous_button_states[button] = is_pressed
        return is_pressed and not was_pressed

    def _process_events(self) -> None:
        import pygame

        for event in pygame.event.get():
            if event.type == pygame.QUIT or self._joystick.is_close_event(event):
                raise ExitException("*** User has closed the application with the joystick.")
            if self._joystick.is_terminate_episode_event(event):
                self._keyboard_listener.request_reset()

    def step(self, action):
        self._process_events()
        if self._button_pressed(self.cfg.pause_button):
            self._keyboard_listener.toggle_stepping()
        if self._button_pressed(self.cfg.single_step_button):
            self._keyboard_listener.request_single_step()
        return super().step(action)


class EpisodeStatsWrapper(gym.ObservationWrapper):
    """Wrapper that flattens policy observations and tracks episode stats."""

    def __init__(
        self, env: gym.Env, obs_groups: dict[str, list | tuple] | None = None, policy: str | None = None
    ) -> None:
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Dict):
            raise ValueError("SB3 requires a Dict observation space containing a 'policy' group.")

        groups = resolve_obs_groups(obs_groups)["policy"]
        missing = [name for name in groups if name not in env.observation_space.spaces]
        if missing:
            raise ValueError(f"SB3 observation groups not found: {', '.join(missing)}.")
        selected = [(name, env.observation_space[name]) for name in groups]
        self._obs_paths = {}
        first_name, first_space = selected[0]
        single_input = policy in ("MlpPolicy", "CnnPolicy")
        if single_input and len(selected) != 1:
            raise ValueError(f"{policy} requires exactly one observation group.")
        self._single_term = None
        if single_input and isinstance(first_space, gym.spaces.Dict):
            first_space = self._unwrap_single_term_space(first_space, policy)
        if len(selected) == 1 and isinstance(first_space, gym.spaces.Box) and policy != "MultiInputPolicy":
            policy_space = first_space
            self._single_group = True
            if len(policy_space.shape) > 2 and policy != "CnnPolicy":
                raise ValueError("A single Box group must be a vector; put images in a dictionary group.")
            self._single_name = first_name
        else:
            self._single_group = False
            self._dict_observation_space = self._build_dict_space(selected)
            policy_space = self._dict_observation_space

        # Flatten observation space if needed for SB3 compatibility
        if isinstance(policy_space, gym.spaces.Box) and len(policy_space.shape) > 1 and policy != "CnnPolicy":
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

        # Simple episode tracking
        self._reset_episode_tracking()
        logger.debug(f"EpisodeStatsWrapper created for env {id(self)}")

    def observation(self, observation: dict[str, Any]) -> np.ndarray | dict[str, Any]:
        """Extract and flatten the policy observation."""

        if self._single_group:
            value = observation[self._single_name]
            if self._single_term is not None:
                value = value[self._single_term]
            return self._convert_observation(value, self.observation_space)
        return {
            key: self._convert_observation(
                observation[group] if term is None else observation[group][term], self._dict_observation_space[key]
            )
            for key, (group, term) in self._obs_paths.items()
        }

    def reset(self, **kwargs: Any) -> tuple[np.ndarray | dict[str, Any], dict[str, Any]]:
        """Reset environment and episode tracking."""
        obs, info = self.env.reset(**kwargs)
        self._reset_episode_tracking()
        return self.observation(obs), info

    def step(self, action: Any) -> tuple[np.ndarray | dict[str, Any], SupportsFloat, bool, bool, dict[str, Any]]:
        """Track episode statistics and process observations."""
        obs, reward, done, truncated, info = self.env.step(action)

        # Track cumulative reward and extract reward components
        self.episode_reward_sum += float(reward)
        self._extract_reward_components()

        # Enhance episode info when episode completes
        if done or truncated:
            self._enhance_episode_info(info)

        return self.observation(obs), reward, done, truncated, info

    @staticmethod
    def _convert_observation(value: Any, space: gym.Space) -> np.ndarray | dict[str, Any]:
        if isinstance(space, gym.spaces.Dict):
            return {
                key: EpisodeStatsWrapper._convert_observation(value[key], child) for key, child in space.spaces.items()
            }
        space = cast(gym.spaces.Box, space)
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        value = np.asarray(value, dtype=space.dtype)
        if value.shape == (1, *space.shape):
            value = value[0]
        if value.size == np.prod(space.shape) and value.shape != space.shape:
            value = value.reshape(space.shape)
        return value

    def _unwrap_single_term_space(
        self, group_space: gym.spaces.Dict, policy: Literal["CnnPolicy", "MlpPolicy"]
    ) -> gym.spaces.Box:
        if len(group_space.spaces) != 1:
            raise ValueError(f"{policy} requires a group containing exactly one term; configure a dedicated group.")
        self._single_term, space = next(iter(group_space.spaces.items()))
        if not isinstance(space, gym.spaces.Box):
            raise ValueError(f"{policy} requires a Box observation term.")
        if policy == "MlpPolicy" and len(space.shape) == 2 and space.shape[0] == 1:
            space = gym.spaces.Box(low=space.low[0], high=space.high[0], dtype=space.dtype.type)
        return space

    def _build_dict_space(self, selected: list[tuple[str, gym.Space]]) -> gym.spaces.Dict:
        entries = {}
        for name, group_space in selected:
            if isinstance(group_space, gym.spaces.Box):
                children = [(name, None, group_space)]
            elif isinstance(group_space, gym.spaces.Dict):
                children = [(f"{name}__{term}", term, space) for term, space in group_space.spaces.items()]
            else:
                raise ValueError(f"Unsupported observation group space for {name!r}.")
            for key, term, space in children:
                if not isinstance(space, gym.spaces.Box):
                    raise ValueError(f"Unsupported nested observation space for {name!r}.")
                if not key or "." in key or key in entries:
                    raise ValueError(f"Invalid or colliding SB3 observation key {key!r}.")
                # Non-concatenated vectors include a batch dimension; images retain their channel dimension.
                if term is not None and len(space.shape) == 2 and space.shape[0] == 1:
                    space = gym.spaces.Box(low=space.low[0], high=space.high[0], dtype=space.dtype.type)
                entries[key] = space
                self._obs_paths[key] = (name, term)
        if not entries:
            raise ValueError("Selected observation groups contain no terms.")
        return gym.spaces.Dict(entries)

    def _extract_reward_components(self) -> None:
        """Extract individual reward component values for detailed logging."""
        try:
            reward_manager = self.get_wrapper_attr("reward_manager")
        except AttributeError:
            return

        if reward_manager is None:
            return

        for name, rewards in reward_manager.get_active_iterable_terms():
            if name not in self.episode_reward_components:
                self.episode_reward_components[name] = 0.0
            if rewards:
                self.episode_reward_components[name] += float(rewards[0])

    def _enhance_episode_info(self, info: dict[str, Any]) -> None:
        """Add reward component breakdown to episode info after Monitor has created it."""
        episode_time = time.time() - self.episode_start_time

        if "episode" not in info:
            info["episode"] = {}

        info["episode"]["episode_time"] = episode_time
        info["episode"]["total_reward"] = self.episode_reward_sum

        for term_name, total in self.episode_reward_components.items():
            info["episode"][f"reward_{term_name}"] = total

        logger.debug(
            f"[ENV-{id(self) % 1000}] Episode completed: reward={self.episode_reward_sum:.2f}, time={episode_time:.2f}s"
        )
        self._reset_episode_tracking()

    def _reset_episode_tracking(self) -> None:
        """Reset episode tracking variables."""
        self.episode_reward_sum = 0.0
        self.episode_start_time = time.time()
        self.episode_reward_components = {}


def resolve_obs_groups(obs_groups: dict[str, list | tuple] | None = None) -> dict[str, list[str]]:
    """Validate and resolve the SB3 policy observation selection."""
    if obs_groups is None:
        return {"policy": ["policy"]}
    if not isinstance(obs_groups, dict) or set(obs_groups) != {"policy"}:
        raise ValueError("SB3 obs_groups must contain only a 'policy' key.")
    groups = obs_groups["policy"]
    if not isinstance(groups, (list, tuple)) or not groups or any(not isinstance(g, str) or not g for g in groups):
        raise ValueError("obs_groups.policy must be a non-empty list of group names.")
    if len(set(groups)) != len(groups):
        raise ValueError("obs_groups.policy contains duplicate group names.")
    return {"policy": list(groups)}
