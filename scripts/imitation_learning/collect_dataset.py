# Viktor Wiberg | viktor.wiberg@algoryx.com

# Entry script for collecting a LeRobotDataset using AGXCave enviroments

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from collections.abc import Callable
from typing import Any, get_args
from pathlib import Path
import os
import tempfile

import gymnasium as gym
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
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
    merge_into_output_dataset,
    WriteMode,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect a LeRobot dataset from an AGXCave environment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--task",
        default="agxcave/Trenching-Vision-Easy-v0",
        help="Gymnasium task id to record from.",
    )
    p.add_argument(
        "--control",
        default="human",
        choices=get_args(ControlMode),
        help="Source of actions for collection.",
    )
    p.add_argument(
        "--teleop_device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Input device used when --control=human.",
    )
    p.add_argument(
        "--dataset_root",
        default=Path("./datasets"),
        help="Base directory where the dataset_id path is created.",
    )
    p.add_argument(
        "--dataset_id",
        required=True,
        help="LeRobot dataset repo id or local dataset name; nested paths are allowed.",
    )
    p.add_argument("--num_episodes", type=int, default=10, help="Number of complete episodes to record.")
    p.add_argument(
        "--num_envs",
        type=int,
        default=1,
        help="Number of parallel environments to use. Human control supports only one environment.",
    )
    p.add_argument("--fps", type=int, default=60, help="Frame rate stored in the LeRobot dataset metadata.")
    p.add_argument(
        "--use_videos",
        action="store_true",
        help="Store visual observations as MP4 videos instead of embedding image data in parquet files.",
    )
    p.add_argument(
        "--on-exist",
        dest="on_exist",
        choices=get_args(WriteMode),
        default="error",
        help="Behavior when the target dataset directory already exists.",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run simulations without a visible window. Not supported with --control=human.",
    )
    p.add_argument(
        "--render_interval",
        type=int,
        default=1,
        help="Steps between rendering visuals. Default=1",
    )
    p.add_argument(
        "--robot_type",
        default="AgxCaveRobot",
        help="Robot type string saved in the LeRobot dataset metadata.",
    )
    p.add_argument(
        "--task_name",
        default="Do something",
        help="Language task label saved with collected episodes.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Torch device used when loading a policy model.",
    )

    policy_settings = p.add_argument_group("Control policy options")
    policy_settings.add_argument(
        "--policy_task",
        default=None,
        help="Task id for pretrained model when --control=policy. Defaults to --task.",
    )
    policy_settings.add_argument(
        "--load_run",
        type=str,
        required=False,
        help="SB3 run timestamp to load when --control=policy, for example 2025-09-01_10-31-06.",
    )
    policy_settings.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="SB3 checkpoint step to load when --control=policy. Use final or omit to load final_model.zip.",
    )
    policy_settings.add_argument(
        "--deterministic_policy",
        action="store_true",
        default=False,
        help="Use deterministic actions when sampling from the loaded policy.",
    )

    lerobot_options = p.add_argument_group("LeRobot options")
    lerobot_options.add_argument(
        "--image_writer_processes",
        type=int,
        default=0,
        help="Number of subprocesses used by LeRobot for asynchronous image writing.",
    )
    lerobot_options.add_argument(
        "--image_writer_threads",
        type=int,
        default=0,
        help="Number of threads used by LeRobot for asynchronous image writing.",
    )
    lerobot_options.add_argument(
        "--batch_encoding_size",
        type=int,
        default=1,
        help="Number of episodes LeRobot batches before encoding videos.",
    )

    p.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity for dataset collection.",
    )
    p.add_argument(
        "agx_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments after '--' passed through to AGX.",
    )
    return p


class _PolicyEnv(gym.Env):
    """Minimal Gym env used to load policy stats without running simulation."""

    def __init__(self, observation_space: gym.Space, action_space: gym.Space) -> None:
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        return _dummy_observation(self.observation_space), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return _dummy_observation(self.observation_space), 0.0, False, False, {}


class _PolicyObsWrapper(EpisodeStatsWrapper):
    """Computes policy observations and applies the SB3 observation wrapper."""

    def __init__(self, env: gym.Env, observation_manager: ObservationManager) -> None:
        self.observation_manager = observation_manager
        super().__init__(_PolicyEnv(observation_manager.space, env.action_space))

    def compute_policy_obs(self) -> Any:
        return self.observation(self.observation_manager.compute())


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


def task_name_to_folder(task_name):
    if "Play" in task_name:  # remove play from task name if it exists
        task_name = task_name.replace("-Play", "")
    name = task_name.rsplit("/", 1)[-1].rsplit("-v", 1)[0]
    name = name.lower().replace("-", "_")
    return f"{name}_sb3"  # Add sb3 suffix


def load_sb3_policy_model(
    task_name: str, load_run: str, checkpoint: str, device: str, policy_obs_wrapepr: _PolicyObsWrapper
) -> tuple[BaseAlgorithm, VecNormalize | None]:
    """Load a saved SB3 policy and its optional VecNormalize statistics."""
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
    logger.info(f"Loading policy from directory: {run_dir}")
    logger.info(f"Loading {model_type}")

    # Auto-detect if normalization was used during training
    use_normalize = os.path.exists(vec_normalize_path)
    if use_normalize:
        logger.info(f"Found VecNormalize file: {vec_normalize_path}")
        logger.info("Using normalized observation for policy.")
    else:
        logger.info(f"No VecNormalize file found for {model_type}. Evaluation will not be normalized.")

    vec_normalize = None
    if use_normalize:
        vec_env = DummyVecEnv(
            [
                lambda: _PolicyEnv(
                    policy_obs_wrapepr.observation_space,
                    policy_obs_wrapepr.action_space,
                )
            ]
        )
        vec_normalize = VecNormalize.load(vec_normalize_path, vec_env)
        vec_normalize.training = False
        vec_normalize.norm_reward = False

    model = PPO.load(checkpoint_path, device=device)
    return model, vec_normalize


def build_policy_action_fn(args: argparse.Namespace, base_env: gym.Env) -> Callable[[Any], Any]:
    """Build the action callback used for policy-controlled collection."""
    if args.load_run is None:
        raise ValueError(
            "--control policy requires --load_run so the SB3 checkpoint can be loaded. "
            "Pass the run timestamp under logs/sb3/<policy-task-folder>/, for example "
            "--load_run 2025-09-01_10-31-06."
        )

    policy_task = args.policy_task if args.policy_task is not None else args.task
    policy_cfg = parse_env_cfg(policy_task, device="cpu", headless=True)

    policy_action_manager = ActionManager(policy_cfg.actions, base_env.unwrapped)
    policy_action_space = policy_action_manager.space
    base_env_action_space = base_env.unwrapped.action_space
    if policy_action_space != base_env_action_space:
        raise ValueError(
            "The policy action space must match the collection environment action space. "
            f"--task {args.task!r} uses {base_env_action_space}; "
            f"--policy_task {policy_task!r} uses {policy_action_space}. "
            "Choose a policy trained with the same action configuration, or pass a compatible "
            "--policy_task."
        )

    policy_obs_manager = ObservationManager(policy_cfg.observations, base_env.unwrapped)
    policy_obs_wrapepr = _PolicyObsWrapper(base_env, policy_obs_manager)

    model, vec_normalize = load_sb3_policy_model(
        task_name=policy_task,
        load_run=args.load_run,
        checkpoint=args.checkpoint,
        policy_obs_wrapepr=policy_obs_wrapepr,
        device=args.device,
    )

    def _policy(obs: Any) -> Any:
        policy_obs = policy_obs_wrapepr.compute_policy_obs()
        if vec_normalize is not None:
            policy_obs_space = policy_obs_wrapepr.observation_space
            normalized_obs = vec_normalize.normalize_obs(_batch_observation(policy_obs, policy_obs_space))
            policy_obs = _unbatch_observation(normalized_obs, policy_obs_space)
        action, _states = model.predict(policy_obs, deterministic=args.deterministic_policy)
        return action

    return _policy


def split_episode_counts(num_episodes: int, num_envs: int) -> list[int]:
    """Distribute episodes as evenly as possible across active worker processes."""
    if num_episodes <= 0:
        return []
    num_workers = min(num_envs, num_episodes)
    base_count, remainder = divmod(num_episodes, num_workers)
    return [base_count + int(worker_idx < remainder) for worker_idx in range(num_workers)]


def collect_worker_dataset(
    worker_id: int,
    num_episodes: int,
    args: argparse.Namespace,
    features: dict[str, Any],
    temp_root: str,
) -> tuple[LeRobotDataset, int]:
    """Collect episodes in one child process and write them to a temporary dataset."""
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    repo_id = f"{args.dataset_id}_worker_{worker_id:03d}"
    output_root = Path(temp_root) / f"worker_{worker_id:03d}"
    env = create_env(
        args.task,
        args.control,
        args.teleop_device,
        headless=True,
        render_interval=args.render_interval,
        agx_args=args.agx_args,
        clear_screen_text=True,
        keep_only_max_steps=True,
    )
    dataset = create_or_open_dataset(
        repo_id=repo_id,
        fps=args.fps,
        features=features,
        output_root=output_root,
        robot_type=args.robot_type,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads,
        batch_encoding_size=args.batch_encoding_size,
        use_videos=args.use_videos,
        on_exist="error",
    )
    policy = build_policy_action_fn(args, env) if args.control == "policy" else None

    logger.info("Worker %d collecting %d episode(s) into %s", worker_id, num_episodes, output_root)
    with LeRobotCollector(
        env, dataset, features, task_name=args.task_name, control=args.control, policy=policy
    ) as collector:
        saved = collector.collect_many(num_episodes)
    return dataset, saved


def collect_worker_datasets(
    args: argparse.Namespace,
    features: dict[str, Any],
    episode_counts: list[int],
    temp_root: Path,
) -> tuple[list[tuple[LeRobotDataset, int]], bool]:
    """Run parallel workers and return their temporary dataset locations."""
    jobs = [(worker_id, count, args, features, str(temp_root)) for worker_id, count in enumerate(episode_counts)]
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=len(jobs))
    async_results = [pool.apply_async(collect_worker_dataset, job) for job in jobs]
    results: list[tuple[LeRobotDataset, int]] = []
    collected = [False] * len(async_results)
    interrupted = False
    try:
        for idx, async_result in enumerate(async_results):
            results.append(async_result.get())
            collected[idx] = True
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("Interrupted; waiting for workers to finalize saved episodes before merging.")
        for idx, async_result in enumerate(async_results):
            if collected[idx]:
                continue
            try:
                results.append(async_result.get(timeout=30.0))
                collected[idx] = True
            except mp.TimeoutError:
                logger.warning("Worker %d did not stop within 30 seconds; its latest episode may be incomplete.", idx)
            except KeyboardInterrupt:
                logger.warning("Second interrupt received; merging datasets collected so far.")
                break
    else:
        pool.close()
    finally:
        if interrupted and not all(collected):
            pool.terminate()
        elif interrupted:
            pool.close()
        pool.join()
    return results, interrupted


def merge_collected_worker_datasets(
    out_root: Path,
    repo_id: str,
    worker_results: list[tuple[LeRobotDataset, int]],
    on_exist: WriteMode,
) -> int:
    """Merge worker datasets that saved at least one episode and return the saved count."""
    saved = sum(worker_saved for _dataset, worker_saved in worker_results)
    worker_datasets = [dataset for dataset, worker_saved in worker_results if worker_saved > 0]
    if not worker_datasets:
        logger.warning("No completed worker episodes were saved; skipping dataset merge.")
        return saved
    _merged_dataset = merge_into_output_dataset(
        output_root=out_root,
        repo_id=repo_id,
        datasets=worker_datasets,
        on_exist=on_exist,
    )
    return saved


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    if args.control == "human" and args.headless:
        raise ValueError(
            "Teleoperation requires a visible simulation window. Remove --headless to enable teleoperation."
        )
    if args.control == "human" and args.num_envs > 1:
        raise ValueError("--num_envs > 1 is only supported for --control random or --control policy.")
    if args.num_envs < 1:
        raise ValueError("--num_envs must be at least 1.")
    if args.num_episodes < 1:
        raise ValueError("--num_episodes must be at least 1.")

    out_root = ensure_output_path(args.dataset_root, args.dataset_id, on_exist=args.on_exist)
    episode_counts = split_episode_counts(args.num_episodes, args.num_envs)
    num_workers = len(episode_counts)

    # Env and features
    base_env = create_env(
        args.task,
        args.control,
        args.teleop_device,
        headless=args.headless if num_workers == 1 else True,
        render_interval=args.render_interval,
        agx_args=args.agx_args,
        clear_screen_text=True,
        keep_only_max_steps=True,
    )
    image_type = "video" if args.use_videos else "image"
    features = get_features_from_env(base_env, image_type)
    logger.info("Features: %s", list(features.keys()))

    if num_workers > 1:
        base_env.close()
        logger.info("Collecting %d episode(s) across %d workers: %s", args.num_episodes, num_workers, episode_counts)
        args.dataset_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"{Path(args.dataset_id).name}_workers_", dir=args.dataset_root
        ) as temp_dir:
            result, interrupted = collect_worker_datasets(args, features, episode_counts, Path(temp_dir))
            saved = merge_collected_worker_datasets(
                out_root=out_root,
                repo_id=args.dataset_id,
                worker_results=result,
                on_exist=args.on_exist,
            )
            status = "interrupted" if interrupted else "complete"
            logger.info("Collection %s. Episodes saved: %d", status, saved)
            logger.info("Dataset path: %s", out_root)
    else:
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

        policy = build_policy_action_fn(args, base_env) if args.control == "policy" else None

        # Collect data
        with LeRobotCollector(
            base_env, dataset, features, task_name=args.task_name, control=args.control, policy=policy
        ) as collector:
            saved = collector.collect_many(args.num_episodes)
            logger.info("Collection complete. Episodes saved: %d", saved)
            logger.info("Dataset path: %s", out_root)


if __name__ == "__main__":
    import time

    start_time = time.time()
    main()
    print("--- %s seconds ---" % (time.time() - start_time))
