import argparse
import os
import sys
import time
import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, cast

import gymnasium as gym
import numpy as np
import yaml
from omegaconf import OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper, VecNormalize

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxenvs.ui.command_control_cfg import JoystickCommandControlCfg, KeyboardCommandControlCfg
from agxcave.agxenvs.ui.viewer import Viewer
from agxcave.agxenvs.utils.dict import replace_strings_with_slices
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import load_cfg_from_registry
from agxcave.agxrl.sb3 import expected_vec_normalize_path, normalize_obs_enabled
from agxcave.agxrl.sb3.wrappers import (
    EpisodeStatsWrapper,
    JoystickCommandControlWrapper,
    JoystickPlayControlWrapper,
    KeyboardCommandControlWrapper,
    KeyBoardListenerWrapper,
    optional_realtime_wrapper,
)

from ..argparse_helper import add_rcs_arg, add_realtime_arg, build_agx_args, realtime_from_args
from ..config_path_utils import deserialize_config_path
from ..hydra_cli_utils import (
    add_hydra_args,
    build_hydra_argv,
)
from .play_common_cli import add_common_options


def configure_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the SB3 source parser."""
    parser = subparsers.add_parser("sb3", help="Play a Stable-Baselines3 policy.")
    parser.set_defaults(func=run)

    add_common_options(parser)
    parser.add_argument(
        "model_path",
        metavar="model-path",
        type=str,
        nargs="?",
        default=None,
        help="Path to a trained SB3 model .zip file.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic policy. Disable with --no-deterministic.",
    )
    parser.add_argument(
        "--command-device",
        choices=["keyboard", "joystick"],
        default=None,
        help="Interactively control the task command with this device.",
    )
    add_realtime_arg(parser)
    add_rcs_arg(parser)
    add_hydra_args(parser, include_multirun=False)

    return parser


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
    if isinstance(reference, Path) and isinstance(value, str):
        return type(reference)(deserialize_config_path(value))
    if isinstance(value, dict):
        reference_values = vars(reference) if hasattr(reference, "__dict__") else reference
        if not isinstance(reference_values, dict):
            reference_values = {}
        return {key: _rehydrate_path_values(item, reference_values.get(key)) for key, item in value.items()}
    if isinstance(value, list) and isinstance(reference, (list, tuple)):
        return [
            _rehydrate_path_values(item, reference[index] if index < len(reference) else None)
            for index, item in enumerate(value)
        ]
    return value

def _rehydrate_enum_values(value: Any, reference: Any) -> Any:
    """Restore serialized enum values using the registered config as a type guide.

    A direct enum in a configuration pair, such as ``(0.4,
    ParamDirection.BOTH_PRIMARY_AND_SECONDARY)``, is saved as a mapping with
    ``_name_`` and ``_value_`` fields. An enum nested one level deeper, such
    as the track-friction pair ``((1.0, PRIMARY_DIRECTION), ...)``, is saved
    as its member-name string instead. For either representation, the matching
    enum member from ``reference`` is returned. Other mappings and sequences
    are traversed with their corresponding reference values until an enum is
    found.
    """
    if isinstance(reference, Enum):
        if isinstance(value, str) and value in type(reference).__members__:
            return type(reference)[value]
        if isinstance(value, dict) and "_value_" in value and isinstance(value.get("_name_"), str):
            return type(reference)[value["_name_"]]
    if isinstance(value, dict):
        reference_values = vars(reference) if hasattr(reference, "__dict__") else reference
        if not isinstance(reference_values, dict):
            reference_values = {}
        return {key: _rehydrate_enum_values(item, reference_values.get(key)) for key, item in value.items()}
    if isinstance(value, list):
        reference_values = reference if isinstance(reference, (list, tuple)) else ()
        return [
            _rehydrate_enum_values(item, reference_values[index] if index < len(reference_values) else None)
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        reference_values = reference if isinstance(reference, (list, tuple)) else ()
        return tuple(
            _rehydrate_enum_values(item, reference_values[index] if index < len(reference_values) else None)
            for index, item in enumerate(value)
        )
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
        env_override_cfg = OmegaConf.from_dotlist(env_overrides)
        # from_dotlist returns a DictConfig, so to_container returns a dict
        env_override_dict = cast(dict, OmegaConf.to_container(env_override_cfg, resolve=True))
        env_cfg.from_dict(replace_strings_with_slices(env_override_dict))

    if agent_overrides:
        agent_override_cfg = OmegaConf.from_dotlist(agent_overrides)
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
        if name in agent_cfg and bool(agent_cfg[name]) != actual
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
    else:
        print("  other controls: e=pause, PageUp=single-step when paused, n=reset episode")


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
        env_cfg.scene.scene_decorator.font_size = 0.014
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

    video_path = None
    if args_cli.video:
        video_dir = os.path.join(os.path.dirname(checkpoint_path), "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"output_{int(time.time())}")
        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    base_env = gym.make(args_cli.task, cfg=env_cfg, agx_args=agx_args)
    policy_env = _wrap_command_control(base_env, command_cfg)

    wrapped_env = EpisodeStatsWrapper(policy_env)
    if not args_cli.headless:
        wrapped_env = KeyBoardListenerWrapper(wrapped_env)
        if args_cli.command_device == "joystick":
            assert isinstance(command_cfg, JoystickCommandControlCfg)
            wrapped_env = JoystickPlayControlWrapper(wrapped_env, command_cfg)
    real_time = realtime_from_args(args_cli)
    wrapped_env = optional_realtime_wrapper(wrapped_env, real_time=real_time)
    env = DummyVecEnv([lambda: wrapped_env])

    if use_normalize:
        assert vec_normalize_path is not None
        env = _build_vec_normalized_env(env, vec_normalize_path, agent_cfg)

    model = PPO.load(checkpoint_path, env=env, device=args_cli.device)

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
    if args_cli.video and video_path:
        # Finish capture and encoding while AGX state is still alive. Otherwise
        # env.close() can release simulation resources before the native capture
        # worker finishes cleanup. Leaving this to process shutdown causes a
        # segmentation fault during headless video playback, even if the
        # episode has completed and the video file has been written.
        base_env.get_wrapper_attr("app").getVideoServerCapture().stopProcess()
        print(f"Video saved to: {video_path}.mp4")
    print("=" * 50)

    env.close()


def run(args_namespace: argparse.Namespace):
    if not getattr(args_namespace, "task", None):
        raise ValueError("You must provide a task to play a trained model.")
    if not args_namespace.model_path:
        raise ValueError("You must provide an SB3 run ID or a path to a trained model .zip file.")

    args_namespace.model_path = _resolve_model_path(args_namespace.model_path)

    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:

        @hydra_task_config(args_namespace.task, "sb3_cfg_entry_point")
        def _play(env_cfg, agent_cfg):
            _run_play(env_cfg, agent_cfg, args_namespace)

        _play()
    finally:
        sys.argv = original_argv
