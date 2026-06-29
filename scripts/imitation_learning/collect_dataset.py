# Viktor Wiberg | viktor.wiberg@algoryx.com

# Entry script for collecting a LeRobotDataset using AGXCave enviroments

from __future__ import annotations

import argparse
import logging
from typing import Any, TypeAlias, get_args
from pathlib import Path
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.managers.action_manager import ActionManager
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
from agxcave.agxrl.lerobot.collectors import LeRobotCollector, ControlMode
from agxcave.agxrl.lerobot.dataset_utils import (
    create_env,
    create_or_open_dataset,
    ensure_output_path,
    get_features_from_env,
    WriteMode,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Collect a LeRobot dataset from an AGXCave environment")
    p.add_argument(
        "--task",
        default="agxcave/Trenching-Vision-Easy-v0",
        help="Task name (e.g., Rock-Capturing-v0)",
    )
    p.add_argument(
        "--dataset_root",
        default=Path("./datasets"),
        help="Base directoy under which the repo_id subpath is created",
    )
    p.add_argument("--dataset_id", required=True, help="repo_id")
    p.add_argument(
        "--teleop_device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Teleoperation device",
    )
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--use_videos", action="store_true", help="Save videos in .mp4 format.")
    p.add_argument(
        "--on-exist",
        dest="on_exist",
        choices=get_args(WriteMode),
        default="error",
        help="What to do if <dataset_root>/<dataset_id> already exists.",
    )
    p.add_argument("--robot_type", default="agx_excavator")
    p.add_argument("--task_name", default="excavation_demo")
    p.add_argument("--control", default="human", choices=get_args(ControlMode))
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on")
    p.add_argument("--load_run", type=str, required=False, help="Run timestamp (e.g., 2025-09-01_10-31-06)")
    p.add_argument(
        "--policy_task",
        default=None,
        help="Task whose observation space and checkpoint folder should be used for policy actions.",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint step number (e.g., 768000). If not provided, uses final model.",
    )
    p.add_argument("--deterministic_policy", action="store_true", default=False, help="Use deterministic policy")

    # LeRobot related things
    p.add_argument("--image_writer_processes", type=int, default=0)
    p.add_argument("--image_writer_threads", type=int, default=0)
    p.add_argument("--batch_encoding_size", type=int, default=1)

    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    p.add_argument("agx_args", nargs=argparse.REMAINDER, help="Args after '--' are passed to AGX")
    return p


def task_name_to_folder(task_name):
    if "Play" in task_name:  # remove play from task name if it exists
        task_name = task_name.replace("-Play", "")
    name = task_name.rsplit("/", 1)[-1].rsplit("-v", 1)[0]
    name = name.lower().replace("-", "_")
    return f"{name}_sb3"  # Add sb3 suffix


class _PolicyObservationEnv(gym.Env):
    """Minimal env used only to load VecNormalize statistics."""

    def __init__(self, observation_space: gym.Space, action_space: gym.Space) -> None:
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        return _dummy_observation(self.observation_space), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return _dummy_observation(self.observation_space), 0.0, False, False, {}


class _ObservationManagerEnv(gym.Env):
    """Minimal env exposing an observation manager's space to EpisodeStatsWrapper."""

    def __init__(self, observation_manager: ObservationManager, action_space: gym.Space) -> None:
        super().__init__()
        self.observation_space = observation_manager.space
        self.action_space = action_space


def _dummy_observation(space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.Dict):
        return {key: _dummy_observation(subspace) for key, subspace in space.spaces.items()}
    raise TypeError(f"Unsupported policy observation space: {type(space).__name__}")


def _batch_observation(obs: Any, space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.asarray(obs)[np.newaxis, ...]
    if isinstance(space, gym.spaces.Dict):
        if not isinstance(obs, dict):
            raise TypeError("Expected a dict observation for Dict observation space.")
        return {key: _batch_observation(obs[key], subspace) for key, subspace in space.spaces.items()}
    raise TypeError(f"Unsupported policy observation space: {type(space).__name__}")


def _unbatch_observation(obs: Any, space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.asarray(obs)[0]
    if isinstance(space, gym.spaces.Dict):
        if not isinstance(obs, dict):
            raise TypeError("Expected a dict observation for Dict observation space.")
        return {key: _unbatch_observation(obs[key], subspace) for key, subspace in space.spaces.items()}
    raise TypeError(f"Unsupported policy observation space: {type(space).__name__}")


class _PolicyObservationAdapter(EpisodeStatsWrapper):
    """Apply EpisodeStatsWrapper observation handling to a standalone observation manager."""

    def __init__(self, env: gym.Env, observation_manager: ObservationManager) -> None:
        self.observation_manager = observation_manager
        super().__init__(_ObservationManagerEnv(observation_manager, env.action_space))

    def compute(self) -> Any:
        return self.observation(self.observation_manager.compute())


def create_policy_observation_adapter(policy_task: str, base_env: gym.Env) -> _PolicyObservationAdapter:
    policy_cfg = parse_env_cfg(policy_task, device="cpu", headless=False)
    policy_obs_manager = ObservationManager(policy_cfg.observations, base_env.unwrapped)
    policy_action_manager = ActionManager(policy_cfg, base_env.unwrapped)
    return _PolicyObservationAdapter(base_env, policy_obs_manager)


def load_sb3_model_from_path(
    task_name: str, load_run: str, checkpoint: str, device: str, policy_obs_adapter: _PolicyObservationAdapter
) -> tuple[BaseAlgorithm, VecNormalize | None]:
    # Construct paths from simplified arguments
    folder_name = task_name_to_folder(task_name)
    run_dir = os.path.join("logs/sb3", folder_name, load_run)

    # Determine if using final model or checkpoint
    if checkpoint is None or checkpoint == "final":
        # Use final model files
        checkpoint_path = os.path.join(run_dir, "final_model.zip")
        vec_normalize_path = os.path.join(run_dir, "vec_normalize.pkl")
        model_type = "final model"
    else:
        # Use checkpoint files
        checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{checkpoint}_steps.zip")
        vec_normalize_path = os.path.join(run_dir, f"vec_normalize_{checkpoint}_steps.pkl")
        model_type = f"checkpoint {checkpoint} steps"
    print(f"Auto-generated folder: {folder_name}")
    print(f"Full run directory: {run_dir}")
    print(f"Loading {model_type}")

    # Auto-detect if normalization was used during training
    use_normalize = os.path.exists(vec_normalize_path)
    if use_normalize:
        print(f"Found VecNormalize file: {vec_normalize_path}")
        print("Using normalization during evaluation.")
    else:
        print(f"No VecNormalize file found for {model_type}. Evaluation will not be normalized.")

    vec_normalize = None
    if use_normalize:
        vec_env = DummyVecEnv(
            [
                lambda: _PolicyObservationEnv(
                    policy_obs_adapter.observation_space,
                    policy_obs_adapter.action_space,
                )
            ]
        )
        vec_normalize = VecNormalize.load(vec_normalize_path, vec_env)
        vec_normalize.training = False
        vec_normalize.norm_reward = False

    model = PPO.load(checkpoint_path, device=device)
    return model, vec_normalize


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    logger = logging.getLogger(__name__)

    out_root = ensure_output_path(args.dataset_root, args.dataset_id, on_exist=args.on_exist)

    # Env and features
    base_env = create_env(
        args.task,
        args.control,
        args.teleop_device,
        agx_args=args.agx_args,
        clear_screen_text=True,
        keep_only_max_steps=True,
    )
    image_type = "video" if args.use_videos else "image"
    features = get_features_from_env(base_env, image_type)
    logger.info("Features: %s", list(features.keys()))

    # Dataset
    dataset = create_or_open_dataset(
        repo_id=args.dataset_id,
        fps=args.fps,
        features=features,
        output_root=out_root,
        robot_type=args.robot_type,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads,
        batch_encoding_size=args.batch_encoding_size,
        use_videos=args.use_videos,
        on_exist=args.on_exist,
    )

    if args.control == "policy":
        if args.load_run is None:
            raise ValueError("You need to set --load_run for --control 'policy'")
        policy_task = args.policy_task if args.policy_task is not None else args.task
        policy_obs_adapter = create_policy_observation_adapter(policy_task, base_env)
        model, vec_normalize = load_sb3_model_from_path(
            task_name=policy_task,
            load_run=args.load_run,
            checkpoint=args.checkpoint,
            policy_obs_adapter=policy_obs_adapter,
            device=args.device,
        )

        def _policy(obs):
            policy_obs = policy_obs_adapter.compute()
            if vec_normalize is not None:
                policy_obs_space = policy_obs_adapter.observation_space
                normalized_obs = vec_normalize.normalize_obs(_batch_observation(policy_obs, policy_obs_space))
                policy_obs = _unbatch_observation(normalized_obs, policy_obs_space)
            action, _states = model.predict(policy_obs, deterministic=args.deterministic_policy)
            return action

        policy = _policy
    else:
        policy = None

    # Collect data
    with LeRobotCollector(
        base_env, dataset, features, task_name=args.task_name, control=args.control, policy=policy
    ) as collector:
        saved = collector.collect_many(args.num_episodes)
        logger.info("Collection complete. Episodes saved: %d", saved)
        logger.info("Dataset path: %s", out_root)


if __name__ == "__main__":
    main()
