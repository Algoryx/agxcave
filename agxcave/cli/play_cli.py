import argparse
import os
import sys
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import load_cfg_from_registry
from agxcave.agxrl.sb3.wrappers import (
    EpisodeStatsWrapper,
    KeyBoardListenerWrapper,
    KeyboardCommandControlWrapper,
    optional_realtime_wrapper,
)
from agxcave.agxenvs.sim.simulation_context import ExitException
import agxcave.agxtasks  # noqa: F401 - task registration
from .argparse_helper import add_rcs_arg, add_realtime_arg, build_agx_args, realtime_from_args, split_passthrough_args
from .hydra_cli_utils import (
    add_hydra_args,
    build_hydra_argv,
)


def configure_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(description="Play a pre-trained SB3 agent in AGX Cave.")

    parser.add_argument("task", type=str, help="Name of the task.")
    parser.add_argument("load_run", type=str, help="Run timestamp (e.g., 2025-09-01_10-31-06).")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint step number (e.g., 768000); use 'final' or leave empty for the final model.",
    )
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of episodes to evaluate.")
    parser.add_argument("--video", action="store_true", default=False, help="Record video during evaluation.")
    parser.add_argument("--deterministic", action="store_true", default=False, help="Use deterministic policy.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on.")
    parser.add_argument(
        "--command-device",
        choices=["keyboard"],
        default=None,
        help="Interactively control the task command with this device.",
    )
    add_realtime_arg(parser)
    add_rcs_arg(parser)
    add_hydra_args(parser)
    return parser


def _agent_cfg_value(agent_cfg, key: str, default):
    if agent_cfg is None:
        return default
    if isinstance(agent_cfg, dict):
        return agent_cfg.get(key, default)
    return getattr(agent_cfg, key, default)


def _build_vec_normalized_env(env: DummyVecEnv, vec_normalize_path: str, agent_cfg) -> DummyVecEnv:
    clip_obs = _agent_cfg_value(agent_cfg, "clip_obs", 10.0)
    gamma = _agent_cfg_value(agent_cfg, "gamma", 0.99)

    env = VecNormalize(
        env,
        training=False,
        norm_obs=True,
        norm_reward=False,
        clip_obs=clip_obs,
        gamma=gamma,
    )
    env = VecNormalize.load(vec_normalize_path, env)
    env.training = False
    env.norm_reward = False
    return env


def _load_command_device_cfg(task_name: str):
    return load_cfg_from_registry(task_name, "command_play_cfg_entry_point")


def _print_command_bindings(command_cfg) -> None:
    print("Interactive command control:")
    for name, mapping in command_cfg.command_mappings.items():
        print(
            f"  {name}: +{mapping.key_positive!s} / -{mapping.key_negative!s} "
            f"(step {mapping.increment}, range [{mapping.min_value}, {mapping.max_value}])"
        )
    print(f"  reset all commands: {command_cfg.reset_key!s}")
    print("  other controls: e=pause, PageUp=single-step when paused, n=reset episode")


def _run_play(env_cfg, agent_cfg, args_cli):
    # override env_cfg to always create a window and use reasonable render_interval.
    env_cfg.sim.headless = False

    command_device_cfg = None
    command_cfg = None
    if args_cli.command_device is not None:
        command_device_cfg = _load_command_device_cfg(args_cli.task)
        command_cfg = command_device_cfg.keyboard_command_control
        env_cfg.sim.render_interval = 1
        env_cfg.scene.scene_decorator.font_size = 0.014
        _print_command_bindings(command_cfg)

    agx_args = build_agx_args(getattr(args_cli, "agx_args", None), rcs=getattr(args_cli, "rcs", False))
    experiment_name = _agent_cfg_value(agent_cfg, "experiment_name", None)
    run_dir = os.path.join("logs", "sb3", experiment_name, args_cli.load_run)

    if args_cli.checkpoint is None or args_cli.checkpoint == "final":
        checkpoint_path = os.path.join(run_dir, "final_model.zip")
        vec_normalize_path = os.path.join(run_dir, "vec_normalize.pkl")
        model_type = "final model"
    else:
        checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{args_cli.checkpoint}_steps.zip")
        vec_normalize_path = os.path.join(run_dir, f"vec_normalize_{args_cli.checkpoint}_steps.pkl")
        model_type = f"checkpoint {args_cli.checkpoint} steps"

    print(f"Auto-generated folder: {experiment_name}")
    print(f"Full run directory: {run_dir}")
    print(f"Loading {model_type}")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")

    use_normalize = os.path.exists(vec_normalize_path)
    if use_normalize:
        print(f"Found VecNormalize file: {vec_normalize_path}")
        print("Using VecNormalize during evaluation.")
    else:
        print(f"No VecNormalize file found for {model_type}. Evaluation will not be normalized.")

    video_path = None
    if args_cli.video:
        video_dir = os.path.join(run_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"output_{int(time.time())}")
        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    base_env = gym.make(args_cli.task, cfg=env_cfg, agx_args=agx_args)
    policy_env = base_env
    if command_cfg is not None:
        command_device_cfg.setup_viewer(base_env)
        policy_env = KeyboardCommandControlWrapper(policy_env, command_cfg)

    wrapped_env = KeyBoardListenerWrapper(EpisodeStatsWrapper(policy_env))
    real_time = realtime_from_args(args_cli)
    wrapped_env = optional_realtime_wrapper(wrapped_env, real_time=real_time)
    env = DummyVecEnv([lambda: wrapped_env])

    if use_normalize:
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
            action, _states = model.predict(obs, deterministic=args_cli.deterministic)
            try:
                obs, reward, done, info = env.step(action)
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
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        print(f"  Reward: {episode_reward:.3f}, Length: {episode_length} steps")

    mean_reward = np.mean(episode_rewards) if episode_rewards else 0.0
    std_reward = np.std(episode_rewards) if episode_rewards else 0.0
    mean_length = np.mean(episode_lengths) if episode_lengths else 0.0

    print("\n" + "=" * 50)
    print("COMMAND-DEVICE PLAY RESULTS" if command_cfg is not None else "EVALUATION RESULTS")
    print("=" * 50)
    print(f"Episodes: {args_cli.num_episodes}")
    print(f"Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
    if episode_rewards:
        print(f"Min/Max reward: {min(episode_rewards):.3f}/{max(episode_rewards):.3f}")
    print(f"Mean length: {mean_length:.1f} steps")
    if args_cli.video and video_path:
        print(f"Video saved to: {video_path}.mp4")
    print("=" * 50)

    env.close()


def main(args_namespace: argparse.Namespace):
    if not getattr(args_namespace, "task", None):
        raise ValueError("You must provide a task to play a trained model.")
    if not getattr(args_namespace, "load_run", None):
        raise ValueError("You must provide a run identifier to locate the saved model directory.")

    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:

        @hydra_task_config(args_namespace.task, "sb3_cfg_entry_point")
        def _play(env_cfg, agent_cfg):
            _run_play(env_cfg, agent_cfg, args_namespace)

        _play()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    parser = configure_parser()
    cli_argv, agx_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_args
    main(args_namespace=args)
