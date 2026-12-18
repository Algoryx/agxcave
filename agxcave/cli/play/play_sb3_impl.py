import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Protocol, cast

import gymnasium as gym
import numpy as np
import yaml
from omegaconf import OmegaConf
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecEnvWrapper, VecNormalize

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxenvs.ui.command_control_cfg import JoystickCommandControlCfg, KeyboardCommandControlCfg
from agxcave.agxenvs.ui.viewer import Viewer
from agxcave.agxenvs.utils.dict import get_field_path_type, replace_slices_with_strings, replace_strings_with_slices
from agxcave.agxenvs.utils.hydra_utils import (
    _rehydrate_enum_values,
    convert_numpy_types_minimal,
    hydra_overrides_to_config,
    hydra_task_config,
)
from agxcave.agxenvs.utils.parse_cfg import load_cfg_from_registry
from agxcave.agxrl.playback import playback_capture_args
from agxcave.agxrl.sb3 import expected_vec_normalize_path, normalize_obs_enabled
from agxcave.agxrl.sb3.wrappers import (
    EpisodeStatsWrapper,
    JoystickCommandControlWrapper,
    JoystickPlayControlWrapper,
    KeyboardCommandControlWrapper,
    KeyBoardListenerWrapper,
)
from agxcave.config_path_utils import deserialize_config_path

from ..argparse_helper import build_agx_args, realtime_from_args
from ..hydra_cli_utils import build_hydra_argv


def _expand_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _resolve_model_path(model_path: str) -> str:
    resolved_path = _expand_path(model_path)
    if not resolved_path.endswith(".zip"):
        raise ValueError(f"Model path must point to an SB3 .zip file: {model_path}")
    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return resolved_path


def _agent_yaml_path(model_path: str) -> str:
    return os.path.join(os.path.dirname(model_path), "agent.yaml")


def _env_yaml_path(model_path: str) -> str:
    return os.path.join(os.path.dirname(model_path), "env.yaml")


def _rehydrate_path_values(value, reference):
    """Restore serialized ``Path`` values using the registered config as a type guide."""
    if isinstance(reference, Path) and isinstance(value, str) and value:
        return type(reference)(deserialize_config_path(value))
    if isinstance(value, dict):
        reference_values = vars(reference) if hasattr(reference, "__dict__") else reference
        if not isinstance(reference_values, dict):
            reference_values = {}
        result = {}
        for key, item in value.items():
            # Check type annotation to support restoring optional and missing paths using strings.
            path_type = get_field_path_type(reference, key)
            if path_type is not None and isinstance(item, str) and item:
                result[key] = path_type(deserialize_config_path(item))
            else:
                result[key] = _rehydrate_path_values(item, reference_values.get(key))
        return result
    if isinstance(value, list) and isinstance(reference, (list, tuple)):
        return [
            _rehydrate_path_values(item, reference[index] if index < len(reference) else None)
            for index, item in enumerate(value)
        ]
    return value


def _load_play_agent_cfg(model_path: str, registered_agent_cfg, task: str):
    agent_yaml_path = _agent_yaml_path(model_path)
    if os.path.isfile(agent_yaml_path):
        with open(agent_yaml_path, encoding="utf-8") as handle:
            agent_cfg = yaml.safe_load(handle)
        if not isinstance(agent_cfg, dict):
            raise ValueError(f"Expected {agent_yaml_path} to contain a YAML mapping.")
        print(f"Using agent config: {agent_yaml_path}")
        return agent_cfg

    print(f"Using registered task agent config for {task}")
    return registered_agent_cfg


def _load_play_env_cfg(model_path: str, registered_env_cfg, task: str):
    """Restore the environment snapshot saved next to a trained model.

    Saved configurations use string representations for slices, so convert
    those values back before updating the registered task configuration.
    """
    env_yaml_path = _env_yaml_path(model_path)
    if os.path.isfile(env_yaml_path):
        with open(env_yaml_path, encoding="utf-8") as handle:
            saved_env_cfg = yaml.safe_load(handle)
        if not isinstance(saved_env_cfg, dict):
            raise ValueError(f"Expected {env_yaml_path} to contain a YAML mapping.")
        saved_env_cfg = _rehydrate_enum_values(replace_strings_with_slices(saved_env_cfg), registered_env_cfg)
        registered_env_cfg.from_dict(_rehydrate_path_values(saved_env_cfg, registered_env_cfg))
        print(f"Using environment config: {env_yaml_path}")
        return registered_env_cfg

    print(f"Using registered task environment config for {task}")
    return registered_env_cfg


def _apply_play_hydra_overrides(env_cfg, agent_cfg: dict, hydra_overrides: list[str]):
    """Apply playback overrides after loading a saved run configuration.

    Hydra applies overrides to the registered task configuration before playback
    restores ``env.yaml`` and ``agent.yaml``. Reapply application overrides here
    so explicitly supplied values take precedence over the saved snapshot.
    """
    env_overrides = []
    agent_overrides = []
    unsupported_overrides = []

    for override in hydra_overrides:
        # Hydra has already handled add/force-add; reapply the resulting value.
        override = override.lstrip("+")
        if override.startswith("env."):
            env_overrides.append(override.removeprefix("env."))
        elif override.startswith("agent."):
            agent_overrides.append(override.removeprefix("agent."))
        elif not override.startswith("hydra."):
            unsupported_overrides.append(override)

    if unsupported_overrides:
        overrides = ", ".join(unsupported_overrides)
        raise ValueError(f"Playback Hydra overrides must target 'env.', 'agent.', or 'hydra.'; received: {overrides}")

    if env_overrides:
        # OmegaConf needs the existing list to interpret numeric path components as indices.
        indexed = any(part.isdecimal() for arg in env_overrides for part in arg.partition("=")[0].split("."))
        base = convert_numpy_types_minimal(replace_slices_with_strings(env_cfg.to_dict())) if indexed else None
        env_override_cfg = hydra_overrides_to_config(env_overrides, base=base)
        env_override_dict = cast(dict, OmegaConf.to_container(env_override_cfg, resolve=True))
        if indexed:
            env_override_dict = _rehydrate_enum_values(env_override_dict, env_cfg)
        env_cfg.from_dict(replace_strings_with_slices(env_override_dict))

    if agent_overrides:
        agent_override_cfg = hydra_overrides_to_config(agent_overrides)
        # merging DictConfigs returns a DictConfig, so to_container returns a dict
        agent_cfg = cast(
            dict,
            OmegaConf.to_container(OmegaConf.merge(OmegaConf.create(agent_cfg), agent_override_cfg), resolve=True),
        )

    return env_cfg, agent_cfg


def _required_vec_normalize_path(model_path: str) -> str:
    vec_normalize_path = expected_vec_normalize_path(model_path)
    if not os.path.isfile(vec_normalize_path):
        raise FileNotFoundError(
            f"agent.normalize_obs is true, but the expected VecNormalize file was not found: {vec_normalize_path}"
        )
    return vec_normalize_path


def _warn_if_vec_normalize_settings_differ_from_agent_config(venv, vec_normalize_path: str, agent_cfg) -> None:
    normalization_settings = {
        "normalize_obs": venv.norm_obs,
        "normalize_rewards": venv.norm_reward,
    }

    mismatches = [
        f"{name} is {bool(agent_cfg[name])!s} in agent config but {actual!s} in VecNormalize"
        for name, actual in normalization_settings.items()
        if name in agent_cfg
        and not (name == "normalize_obs" and agent_cfg.get("policy") == "CnnPolicy" and not actual)
        and bool(agent_cfg[name]) != actual
    ]

    if mismatches:
        warnings.warn(
            f"Loaded VecNormalize settings differ from agent config ({vec_normalize_path}): "
            f"{'; '.join(mismatches)}. The VecNormalize values will be used during play.",
            RuntimeWarning,
            stacklevel=2,
        )


def _build_vec_normalized_env(env: DummyVecEnv, vec_normalize_path: str, agent_cfg) -> VecEnvWrapper:
    venv = VecNormalize.load(vec_normalize_path, env)
    _warn_if_vec_normalize_settings_differ_from_agent_config(venv, vec_normalize_path, agent_cfg)
    venv.training = False
    return venv


class _CommandPlayCfg(Protocol):
    keyboard_command_control: KeyboardCommandControlCfg
    joystick_command_control: JoystickCommandControlCfg


def _select_command_cfg(task_name: str, command_device: str) -> KeyboardCommandControlCfg | JoystickCommandControlCfg:
    device_cfg = cast(_CommandPlayCfg, load_cfg_from_registry(task_name, "command_play_cfg_entry_point"))
    if command_device == "keyboard" and hasattr(device_cfg, "keyboard_command_control"):
        return device_cfg.keyboard_command_control
    if command_device == "joystick" and hasattr(device_cfg, "joystick_command_control"):
        return device_cfg.joystick_command_control
    raise ValueError(f"Task {task_name!r} does not configure --command-device {command_device!r}.")


def _wrap_command_control(
    env: gym.Env, command_cfg: KeyboardCommandControlCfg | JoystickCommandControlCfg | None
) -> gym.Env:
    if command_cfg is None:
        return env
    if isinstance(command_cfg, KeyboardCommandControlCfg):
        return KeyboardCommandControlWrapper(env, command_cfg)
    return JoystickCommandControlWrapper(env, command_cfg)


def _print_command_bindings(
    command_device: str,
    command_cfg: KeyboardCommandControlCfg | JoystickCommandControlCfg,
) -> None:
    print("Interactive command control:")
    if command_device == "keyboard":
        keyboard_command_cfg = cast(KeyboardCommandControlCfg, command_cfg)
        for name, mapping in keyboard_command_cfg.command_mappings.items():
            print(
                f"  {name}: +{mapping.key_positive!s} / -{mapping.key_negative!s} "
                f"(step {mapping.increment}, range [{mapping.min_value}, {mapping.max_value}])"
            )
        print(f"  reset all commands: {keyboard_command_cfg.reset_key!s}")
        print("  other controls: e=pause/resume, r=single-step while paused, n=reset episode")
    elif command_device == "joystick":
        joystick_command_cfg = cast(JoystickCommandControlCfg, command_cfg)
        for name, mapping in joystick_command_cfg.command_mappings.items():
            if isinstance(mapping, JoystickCommandControlCfg.CommandAxisMappingCfg):
                control_name = mapping.axis.get_name(joystick_command_cfg.joystick_naming_convention)
            elif isinstance(mapping, JoystickCommandControlCfg.CommandTriggerMappingCfg):
                positive = mapping.trigger_positive.get_name(joystick_command_cfg.joystick_naming_convention)
                negative = mapping.trigger_negative.get_name(joystick_command_cfg.joystick_naming_convention)
                control_name = f"{positive}/{negative}"
            else:
                raise TypeError(f"Unsupported joystick command mapping: {type(mapping)!r}")
            print(f"  {name}: {control_name} (range [{mapping.min_value}, {mapping.max_value}])")
        if joystick_command_cfg.camera_control is not None:
            print("  camera orbit: R3")
            print("  camera zoom: D-pad Up/Down")
        print("  reset all commands: Cross/A")
        print("  start new episode: Create/View")
        print("  pause/continue: Square/X")
        print("  step once while paused: Triangle/Y")
        print("  close simulation: Options/Menu")


def _print_play_results(
    command_device_enabled: bool,
    episode_rewards: list[float],
    episode_lengths: list[int],
    requested_episodes: int,
    exit_early: bool,
) -> None:
    """Print playback results for completed episodes only."""
    mean_reward = np.mean(episode_rewards) if episode_rewards else 0.0
    std_reward = np.std(episode_rewards) if episode_rewards else 0.0
    mean_length = np.mean(episode_lengths) if episode_lengths else 0.0

    print("\n" + "=" * 50)
    print("COMMAND-DEVICE PLAY RESULTS" if command_device_enabled else "EVALUATION RESULTS")
    print("=" * 50)
    print(f"Episodes: {len(episode_rewards)}")
    if exit_early:
        print(f"Requested episodes: {requested_episodes} (stopped early)")
    print(f"Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
    if episode_rewards:
        print(f"Min/Max reward: {min(episode_rewards):.3f}/{max(episode_rewards):.3f}")
    print(f"Mean length: {mean_length:.1f} steps")


def _run_play(env_cfg, agent_cfg, args_cli):
    checkpoint_path = _resolve_model_path(args_cli.model_path)
    env_cfg = _load_play_env_cfg(checkpoint_path, env_cfg, args_cli.task)
    env_cfg.play_mode()
    agent_cfg = _load_play_agent_cfg(checkpoint_path, agent_cfg, args_cli.task)
    env_cfg, agent_cfg = _apply_play_hydra_overrides(env_cfg, agent_cfg, args_cli.hydra_overrides)

    if args_cli.headless and args_cli.command_device is not None:
        raise ValueError("--command-device requires a visible window; omit --headless.")
    if args_cli.render_interval == 0 and (not args_cli.headless or args_cli.video):
        raise ValueError("--render-interval 0 requires --headless and cannot be combined with --video.")

    env_cfg.sim.headless = args_cli.headless
    if args_cli.render_interval is not None:
        env_cfg.sim.render_interval = args_cli.render_interval
    # Saved headless training runs may disable draws. Visible playback and video
    # need scheduled rendering to initialize the camera and show frames.
    if not env_cfg.sim.headless or args_cli.video:
        env_cfg.sim.render_interval = max(1, env_cfg.sim.render_interval)

    command_cfg = None
    if args_cli.command_device is not None:
        command_cfg = _select_command_cfg(args_cli.task, args_cli.command_device)
        if args_cli.command_device == "joystick":
            if not isinstance(command_cfg, JoystickCommandControlCfg):
                raise TypeError("Joystick command control must use JoystickCommandControlCfg.")
            if command_cfg.camera_control is not None:
                viewer_cfg = env_cfg.scene.viewer
                if viewer_cfg is None:
                    raise RuntimeError("Joystick camera control requires a configured viewer.")
                if Viewer.resolve_camera_mode(viewer_cfg) != "orbit":
                    raise RuntimeError("Joystick camera control requires an orbit camera.")
        env_cfg.scene.scene_decorator.font_size = 18.0
        _print_command_bindings(args_cli.command_device, command_cfg)

    agx_args = build_agx_args(getattr(args_cli, "agx_args", None), rcs=getattr(args_cli, "rcs", False))

    print(f"Loading model: {checkpoint_path}")
    use_normalize = normalize_obs_enabled(agent_cfg)
    if use_normalize:
        vec_normalize_path = _required_vec_normalize_path(checkpoint_path)
        print(f"agent.normalize_obs is true. Loading VecNormalize file: {vec_normalize_path}")
    else:
        vec_normalize_path = None
        print("agent.normalize_obs is false. Evaluation will not be normalized.")

    capture_path = None
    if args_cli.video and "--videoName" not in agx_args:
        video_dir = Path(checkpoint_path).parent / "video"
        video_dir.mkdir(exist_ok=True)
        capture_path = str(video_dir / f"output_{time.time_ns()}.webm")
    agx_args = playback_capture_args(
        agx_args, capture_video=args_cli.video, video_path=capture_path, render_interval=env_cfg.sim.render_interval
    )

    video_path: Path | None = None
    env: gym.Env | VecEnv = gym.make(args_cli.task, cfg=env_cfg, agx_args=agx_args)
    try:
        if args_cli.video:
            capture_options = env.get_wrapper_attr("app").options()
            if capture_options.captureVideo:
                video_path = Path(capture_options.videoName)

        env = _wrap_command_control(env, command_cfg)
        env = EpisodeStatsWrapper(env, obs_groups=agent_cfg.get("obs_groups"), policy=agent_cfg.get("policy"))
        if not args_cli.headless:
            env = KeyBoardListenerWrapper(env)
            if args_cli.command_device == "joystick":
                assert isinstance(command_cfg, JoystickCommandControlCfg)
                env = JoystickPlayControlWrapper(env, command_cfg)
        real_time = realtime_from_args(args_cli)
        wrapped_env = optional_realtime_wrapper(env, real_time=bool(real_time), real_time_factor=real_time or 1.0)
        env = wrapped_env
        env = DummyVecEnv([lambda: wrapped_env])

        if use_normalize:
            assert vec_normalize_path is not None
            env = _build_vec_normalized_env(env, vec_normalize_path, agent_cfg)

        # Load the appropriate model type based on algorithm
        algorithm = getattr(args_cli, "algorithm", "PPO")
        if algorithm == "PPO":
            model = PPO.load(checkpoint_path, env=env, device=args_cli.device)
        elif algorithm == "SAC":
            model = SAC.load(checkpoint_path, env=env, device=args_cli.device)
        else:
            raise ValueError(f"Unsupported SB3 algorithm: {algorithm}")

        episode_rewards: list[float] = []
        episode_lengths: list[int] = []

        exit_early = False
        obs = env.reset()

        for episode in range(args_cli.num_episodes):
            if exit_early:
                break

            print(f"Episode {episode + 1}/{args_cli.num_episodes}")

            episode_reward = 0.0
            episode_length = 0
            done = False
            while not done:
                # DummyVecEnv only returns tuple observations for Tuple observation spaces, which tasks do not use.
                policy_obs = cast(np.ndarray | dict[str, np.ndarray], obs)
                action, _states = model.predict(policy_obs, deterministic=args_cli.deterministic)
                try:
                    obs, reward, done, _info = env.step(action)
                except ExitException as e:
                    print(e)
                    exit_early = True
                    break

                if isinstance(reward, np.ndarray):
                    reward = reward[0]
                if isinstance(done, np.ndarray):
                    done = done[0]
                episode_reward += reward
                episode_length += 1
            if exit_early:
                break
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            print(f"  Reward: {episode_reward:.3f}, Length: {episode_length} steps")

        _print_play_results(
            command_device_enabled=command_cfg is not None,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
            requested_episodes=args_cli.num_episodes,
            exit_early=exit_early,
        )
    finally:
        # SimulationContext closes the agxRender session and flushes its capture.
        env.close()

    if video_path is not None:
        if video_path.is_file() and video_path.stat().st_size > 0:
            print(f"Video saved to: {video_path}")
        else:
            warnings.warn(f"No video was recorded at {video_path}.", stacklevel=2)
    print("=" * 50)


def run(args_namespace: argparse.Namespace):
    if not getattr(args_namespace, "task", None):
        raise ValueError("You must provide a task to play a trained model.")
    if not args_namespace.model_path:
        raise ValueError("You must provide an SB3 run ID or a path to a trained model .zip file.")

    args_namespace.model_path = _resolve_model_path(args_namespace.model_path)

    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:
        agent_cfg_entry_point = f"sb3_{args_namespace.algorithm.lower()}_cfg_entry_point"

        @hydra_task_config(args_namespace.task, agent_cfg_entry_point)
        def _play(env_cfg, agent_cfg):
            _run_play(env_cfg, agent_cfg, args_namespace)

        _play()
    finally:
        sys.argv = original_argv
