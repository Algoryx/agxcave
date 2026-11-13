# Karam Daaboul | daaboul@fzi.de

import argparse
import os
import time
from pathlib import Path
from typing import cast
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import gymnasium as gym

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import get_task_and_clean_args
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.agxrl.training_paths import task_output_path
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper, KeyBoardListenerWrapper
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.cli.argparse_helper import add_rcs_arg, add_realtime_arg, build_agx_args, realtime_from_args
from agxcave.cli.play.play_sb3_impl import _apply_play_hydra_overrides, _load_play_env_cfg
import agxcave.agxtasks  # noqa: F401 - task registration


def add_play_args(parser):
    parser.add_argument("--task", type=str, required=True, help="Name of the task.")
    parser.add_argument(
        "--load-run",
        type=str,
        required=True,
        help="Run timestamp under agxcave_outputs/sb3/<task>/<experiment>, or an explicit run directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint step number (e.g., 768000). If not provided, uses final model.",
    )
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--video", action="store_true", default=False, help="Record video during evaluation")
    parser.add_argument("--deterministic", action="store_true", default=False, help="Use deterministic policy")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on")
    add_realtime_arg(parser)
    add_rcs_arg(parser)
    parser.add_argument("agx_args", nargs=argparse.REMAINDER, help="Additional AGX arguments")


parser = argparse.ArgumentParser(
    description="Evaluate trained SB3 agent in AGX Cave environments. If no checkpoint is specified, uses final model."
)
add_play_args(parser)
_, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])
task_name: str = args_cli.task


@hydra_task_config(task_name, "sb3_ppo_cfg_entry_point")
def main(env_cfg, agent_cfg):
    folder_name = agent_cfg["experiment_name"]
    explicit_dir = Path(to_absolute_path(args_cli.load_run))
    run_dir = (
        str(explicit_dir)
        if explicit_dir.is_dir() or Path(args_cli.load_run).is_absolute()
        else to_absolute_path(
            os.path.join("agxcave_outputs", "sb3", task_output_path(task_name), folder_name, args_cli.load_run)
        )
    )

    # Determine if using final model or checkpoint
    if args_cli.checkpoint is None or args_cli.checkpoint == "final":
        # Use final model files
        checkpoint_path = os.path.join(run_dir, "final_model.zip")
        vec_normalize_path = os.path.join(run_dir, "vec_normalize.pkl")
        model_type = "final model"
    else:
        # Use checkpoint files
        checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{args_cli.checkpoint}_steps.zip")
        vec_normalize_path = os.path.join(run_dir, f"vec_normalize_{args_cli.checkpoint}_steps.pkl")
        model_type = f"checkpoint {args_cli.checkpoint} steps"

    print(f"Auto-generated folder: {folder_name}")
    print(f"Full run directory: {run_dir}")
    print(f"Loading {model_type}")

    # Verify checkpoint exists
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")

    cfg = _load_play_env_cfg(checkpoint_path, env_cfg, task_name)
    cfg.play_mode()
    cfg, agent_cfg = _apply_play_hydra_overrides(cfg, agent_cfg, HydraConfig.get().overrides.task)
    cfg.sim.headless = False
    cfg.sim.render_interval = max(1, cfg.sim.render_interval)

    # Auto-detect if normalization was used during training
    use_normalize = os.path.exists(vec_normalize_path)
    if use_normalize:
        print(f"Found VecNormalize file: {vec_normalize_path}")
        print("Using normalization during evaluation.")
    else:
        print(f"No VecNormalize file found for {model_type}. Evaluation will not be normalized.")

    agx_args = build_agx_args(args_cli.agx_args, rcs=args_cli.rcs)
    video_path: str | None = None
    if args_cli.video:
        video_dir = os.path.join(run_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"output_{int(time.time())}")

        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    base_env = gym.make(task_name, cfg=cfg, render_mode="human", agx_args=agx_args)
    wrapped_env = KeyBoardListenerWrapper(EpisodeStatsWrapper(base_env))
    real_time = realtime_from_args(args_cli)
    wrapped_env = optional_realtime_wrapper(wrapped_env, real_time=bool(real_time), real_time_factor=real_time or 1.0)
    # wrapped_env = EpisodeStatsWrapper(base_env)
    env = DummyVecEnv([lambda: wrapped_env])

    if use_normalize:
        env = VecNormalize(
            env,
            training=False,
            norm_obs=True,
            norm_reward=False,
            clip_obs=agent_cfg.get("clip_obs", 10.0),
            gamma=agent_cfg["gamma"],
        )
        env = VecNormalize.load(vec_normalize_path, env)
        env.training = False
        env.norm_reward = False

    model = PPO.load(checkpoint_path, env=env, device=args_cli.device)

    episode_rewards = []
    episode_lengths = []

    exit_early = False

    for episode in range(args_cli.num_episodes):
        if exit_early:
            break

        print(f"Episode {episode + 1}/{args_cli.num_episodes}")

        obs = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            action, _states = model.predict(cast(np.ndarray, obs), deterministic=args_cli.deterministic)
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

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Episodes: {args_cli.num_episodes}")
    print(f"Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
    print(f"Mean length: {mean_length:.1f} steps")
    print(f"Min/Max reward: {min(episode_rewards):.3f}/{max(episode_rewards):.3f}")

    if video_path is not None:
        print(f"Video saved to: {video_path}.mp4")

    print("=" * 50)

    env.close()


if __name__ == "__main__":
    main()
