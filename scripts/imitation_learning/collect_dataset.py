# Entry script for collecting a LeRobotDataset using AGX Cave enviroments

from __future__ import annotations

import argparse
import logging
import math
import multiprocessing as mp
import tempfile
from pathlib import Path
from typing import Any, cast, get_args

import gymnasium as gym
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.agxrl.lerobot.collectors import ControlMode, LeRobotCollector
from agxcave.agxrl.lerobot.dataset_utils import (
    WriteMode,
    create_or_open_dataset,
    ensure_output_path,
    get_features_from_env,
    merge_into_output_dataset,
)
from agxcave.agxrl.lerobot.environment import create_env
from agxcave.agxrl.lerobot.policy_control_utils import build_policy_action_fn
from agxcave.cli.argparse_helper import add_realtime_arg

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect a LeRobot dataset from an AGX Cave environment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--task",
        required=True,
        help="Gymnasium task id to record from.",
    )
    p.add_argument(
        "--control",
        default="human",
        choices=get_args(ControlMode),
        help="Source of actions for collection.",
    )
    p.add_argument(
        "--teleop-device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Input device used when --control=human.",
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("./datasets"),
        help="Base directory where the dataset-id path is created.",
    )
    p.add_argument(
        "--dataset-id",
        required=True,
        help="LeRobot dataset repo id or local dataset name; nested paths are allowed.",
    )
    p.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of complete episodes to record.",
    )
    p.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of parallel environments to use. Human control supports only one environment.",
    )
    p.add_argument(
        "--fps",
        type=int,
        help="Override the task's command frequency with a positive integer frame rate for dataset timestamps.",
    )
    add_realtime_arg(p)
    p.add_argument(
        "--use-videos",
        action="store_true",
        help="Store RGB observations as MP4 videos.",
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
        "--render-interval",
        type=int,
        default=1,
        help="Steps between rendering visuals. Default=1",
    )
    p.add_argument(
        "--task-instruction",
        default="Do something",
        help="Natural-language task instruction stored with every collected episode.",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override the task's episode step limit. Ignored with --keep-task-terminations.",
    )
    p.add_argument(
        "--keep-task-terminations",
        action="store_true",
        default=False,
        help=(
            "Keep the task's rules for ending episodes early. By default, "
            "episodes end at the step limit or when the operator requests "
            "termination through teleoperation."
        ),
    )
    p.add_argument(
        "--keep-infeasible-actions",
        action="store_true",
        default=False,
        help="Keep frames containing task-space actions rejected by the inverse kinematics solver.",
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
        "--policy-task",
        default=None,
        help="Task id for pretrained model when --control=policy. Defaults to --task.",
    )
    policy_settings.add_argument(
        "--policy-run-dir",
        type=str,
        required=False,
        help="Path to the directory of the SB3 model with which to collect data.",
    )
    policy_settings.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="SB3 checkpoint step to load when --control=policy. Use final or omit to load final_model.zip.",
    )
    policy_settings.add_argument(
        "--deterministic-policy",
        action="store_true",
        default=False,
        help="Use deterministic actions when sampling from the loaded policy.",
    )

    lerobot_options = p.add_argument_group("LeRobot options")
    lerobot_options.add_argument(
        "--image-writer-processes",
        type=int,
        default=0,
        help="Number of subprocesses used by LeRobot for asynchronous image writing.",
    )
    lerobot_options.add_argument(
        "--image-writer-threads",
        type=int,
        default=0,
        help="Number of threads used by LeRobot for asynchronous image writing.",
    )
    lerobot_options.add_argument(
        "--batch-encoding-size",
        type=int,
        default=1,
        help="Number of episodes LeRobot batches before encoding videos.",
    )
    p.add_argument(
        "--log-level",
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

    env, dataset, features = make_env_and_dataset(args, output_root, repo_id, on_exist="error", headless=args.headless)
    policy = (
        build_policy_action_fn(
            base_env=env,
            task=args.task,
            policy_task=args.policy_task,
            run_dir=args.policy_run_dir,
            checkpoint=args.checkpoint,
            device=args.device,
            deterministic_policy=args.deterministic_policy,
        )
        if args.control == "policy"
        else None
    )

    logger.info("Worker %d collecting %d episode(s) into %s", worker_id, num_episodes, output_root)
    with LeRobotCollector(
        env,
        dataset,
        features,
        task_name=args.task_instruction,
        control=args.control,
        policy=policy,
        policy_reset=policy.reset if policy is not None else None,
        keep_infeasible_actions=args.keep_infeasible_actions,
    ) as collector:
        saved = collector.collect_many(num_episodes)
    return dataset, saved


def collect_worker_datasets(
    args: argparse.Namespace,
    episode_counts: list[int],
    temp_root: Path,
) -> tuple[list[tuple[LeRobotDataset, int]], bool]:
    """Run parallel workers and return their temporary dataset locations."""
    jobs = [(worker_id, count, args, str(temp_root)) for worker_id, count in enumerate(episode_counts)]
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
        if not all(collected):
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


def make_env_and_dataset(
    args: argparse.Namespace, output_root: Path, repo_id: str, on_exist: WriteMode = "error", headless: bool = False
) -> tuple[gym.Env, LeRobotDataset, dict[str, Any]]:
    env = create_env(
        args.task,
        args.control,
        args.teleop_device,
        headless=headless,
        render_interval=args.render_interval,
        agx_args=args.agx_args,
        clear_screen_text=True,
        keep_only_max_steps=not args.keep_task_terminations,
        max_steps=args.max_steps,
    )
    try:
        fps = args.fps
        command_hz = None
        if fps is None:
            command_hz = 1 / cast(ManagerBasedEnv, env.unwrapped).step_dt
            fps = max(1, round(command_hz))

        image_type = "video" if args.use_videos else "image"
        features = get_features_from_env(
            env,
            image_type,
            include_action_acceptance_annotation=args.keep_infeasible_actions,
        )
        logger.info("Features: %s", list(features.keys()))

        appending = on_exist == "append" and output_root.exists()
        dataset = create_or_open_dataset(
            repo_id=repo_id,
            fps=fps,
            features=features,
            output_root=output_root,
            robot_type=args.task,
            image_writer_processes=args.image_writer_processes,
            image_writer_threads=args.image_writer_threads,
            batch_encoding_size=args.batch_encoding_size,
            use_videos=args.use_videos,
            on_exist=on_exist,
        )
    except BaseException:
        env.close()
        raise

    if command_hz is not None and not math.isclose(command_hz, dataset.fps):
        if appending:
            rate_message = f"The existing dataset uses {dataset.fps} FPS. Appended episodes will retain this rate."
            advice = "Consider collecting a new dataset with a matching frame rate."
        else:
            rate_message = f"The dataset frame rate was rounded to {dataset.fps} FPS."
            advice = "Adjust the simulation timestep or decimation to match the dataset's integer frame rate."
        logger.warning(
            "The task's command frequency is %g Hz. %s "
            "Dataset timestamps drift from simulation time, which may affect playback speed and policy training. %s",
            command_hz,
            rate_message,
            advice,
        )
    logger.info("Dataset frame rate: %d FPS", dataset.fps)

    real_time = args.realtime if args.realtime is not None else (0.0 if headless else 1.0)
    return (
        optional_realtime_wrapper(env, real_time=bool(real_time), real_time_factor=real_time or 1.0),
        dataset,
        features,
    )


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
        raise ValueError("--num-envs > 1 is only supported for --control random or --control policy.")
    if args.num_envs < 1:
        raise ValueError("--num-envs must be at least 1.")
    if args.num_episodes < 1:
        raise ValueError("--num-episodes must be at least 1.")
    if args.fps is not None and args.fps < 1:
        raise ValueError("--fps must be a positive integer.")

    out_root = ensure_output_path(args.dataset_root, args.dataset_id, on_exist=args.on_exist)
    episode_counts = split_episode_counts(args.num_episodes, args.num_envs)
    num_workers = len(episode_counts)

    if num_workers > 1:
        logger.info("Collecting %d episode(s) across %d workers: %s", args.num_episodes, num_workers, episode_counts)
        args.dataset_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"{Path(args.dataset_id).name}_workers_", dir=args.dataset_root
        ) as temp_dir:
            result, interrupted = collect_worker_datasets(args, episode_counts, Path(temp_dir))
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
        base_env, dataset, features = make_env_and_dataset(
            args, out_root, repo_id=args.dataset_id, on_exist=args.on_exist, headless=args.headless
        )
        policy = (
            build_policy_action_fn(
                base_env=base_env,
                task=args.task,
                policy_task=args.policy_task,
                run_dir=args.policy_run_dir,
                checkpoint=args.checkpoint,
                device=args.device,
                deterministic_policy=args.deterministic_policy,
            )
            if args.control == "policy"
            else None
        )

        # Collect data
        with LeRobotCollector(
            base_env,
            dataset,
            features,
            task_name=args.task_instruction,
            control=args.control,
            policy=policy,
            policy_reset=policy.reset if policy is not None else None,
            keep_infeasible_actions=args.keep_infeasible_actions,
        ) as collector:
            saved = collector.collect_many(args.num_episodes)
            logger.info("Collection complete. Episodes saved: %d", saved)
            logger.info("Dataset path: %s", out_root)


if __name__ == "__main__":
    main()
