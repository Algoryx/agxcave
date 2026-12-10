"""Replay selected LeRobot dataset episodes in an AGX Cave environment."""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig

log = logging.getLogger("replay_lerobot")


def parse_episode_indices(value: str) -> list[int]:
    """Parse episode selections like ``0,2,5-7``."""
    indices: list[int] = []
    seen: set[int] = set()

    for part in value.split(","):
        part = part.strip()
        if not part:
            continue

        if "-" in part:
            start_text, end_text = part.split("-", maxsplit=1)
            start = int(start_text)
            end = int(end_text)
            if start > end:
                raise ValueError(f"Episode range start must be <= end, got {part!r}.")
            values = range(start, end + 1)
        else:
            values = [int(part)]

        for episode_index in values:
            if episode_index < 0:
                raise ValueError(f"Episode indices must be non-negative, got {episode_index}.")
            if episode_index not in seen:
                indices.append(episode_index)
                seen.add(episode_index)

    if not indices:
        raise ValueError("At least one episode index must be provided.")
    return indices


def get_action_feature_keys(features: dict[str, dict[str, Any]]) -> list[str]:
    action_keys = [key for key in features if key == "action" or key.startswith("action.")]
    if not action_keys:
        raise ValueError("Dataset does not define any action features.")
    return action_keys


def get_action_names(features: dict[str, dict[str, Any]], action_keys: list[str] | None = None) -> list[str]:
    action_keys = action_keys or get_action_feature_keys(features)
    names: list[str] = []
    for key in action_keys:
        names.extend(features[key]["names"])
    return names


def _as_action_vector(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32).reshape(-1)


def frame_action_to_robot_action(
    frame: dict[str, Any],
    features: dict[str, dict[str, Any]],
    action_keys: list[str] | None = None,
) -> dict[str, float]:
    action_keys = action_keys or get_action_feature_keys(features)
    robot_action: dict[str, float] = {}

    for key in action_keys:
        if key not in frame:
            raise KeyError(f"Dataset frame is missing action key {key!r}.")

        names = features[key]["names"]
        values = _as_action_vector(frame[key])
        if len(values) != len(names):
            raise ValueError(f"Action key {key!r} expected {len(names)} value(s), got {len(values)}.")

        robot_action.update({name: float(values[i]) for i, name in enumerate(names)})

    return robot_action


def collect_actions_by_episode(dataset, features: dict[str, dict[str, Any]]) -> dict[int, list[dict[str, float]]]:
    action_keys = get_action_feature_keys(features)
    actions_by_episode: dict[int, list[dict[str, float]]] = defaultdict(list)

    for frame_index in range(len(dataset)):
        frame = dataset.get_raw_item(frame_index)
        episode_index = int(frame["episode_index"])
        actions_by_episode[episode_index].append(frame_action_to_robot_action(frame, features, action_keys))

    return dict(actions_by_episode)


def add_replay_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-id", required=True, help="LeRobot dataset repo_id to replay.")
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("datasets"), help="Base dir where datasets are stored."
    )
    parser.add_argument(
        "--episodes",
        required=True,
        help="Episode indices to replay, e.g. '0', '0,2,5', or '3-7'.",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="AGX Cave task name. Defaults to dataset metadata 'robot_type'.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Max number of env steps per episode. Defaults to task config.",
    )
    parser.add_argument("--headless", action="store_true", default=False, help="Run AGX without the viewer.")
    parser.add_argument("--real-time", action="store_true", default=False, help="Pace replay using dataset fps.")
    parser.add_argument("--rate", type=float, default=1.0, help="Replay speed multiplier used with --real-time.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    parser.add_argument("--video", action="store_true", default=False, help="Record video during replay.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay selected LeRobot dataset episodes in AGX Cave.")
    add_replay_args(parser)
    args = parser.parse_args()
    args.episodes = parse_episode_indices(args.episodes)
    if args.rate <= 0:
        raise ValueError("--rate must be greater than zero.")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    ds_root = args.dataset_root / Path(args.dataset_id)
    dataset = LeRobotDataset(repo_id=args.dataset_id, root=str(ds_root), episodes=args.episodes)
    task = args.task if args.task is not None else dataset.meta.info.get("robot_type")
    if not isinstance(task, str):
        raise TypeError("Task must be provided with --task or stored as string metadata field 'robot_type'.")

    features = dataset.meta.features
    action_features = get_action_feature_keys(features)
    input_features = [key for key in features if key.startswith("observation.")]
    actions_by_episode = collect_actions_by_episode(dataset, features)

    missing_episodes = [episode for episode in args.episodes if episode not in actions_by_episode]
    if missing_episodes:
        raise ValueError(f"Dataset did not contain requested episode(s): {missing_episodes}.")

    video_path = None
    if args.video:
        video_dir = ds_root / "video"
        os.makedirs(video_dir, exist_ok=True)
        episode_label = "_".join(str(episode) for episode in args.episodes)
        video_path = str(video_dir / f"replay_episodes_{episode_label}_{int(time.time())}")

    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            id=args.dataset_id.replace("/", "_"),
            task=task,
            dataset_id=args.dataset_id,
            dataset_root=str(args.dataset_root),
            seed=args.seed,
            max_steps=args.max_steps,
            agx_args=[],
            input_features=input_features,
            output_features=action_features,
            capture_eval_video=args.video,
            captured_eval_video_path=video_path,
            headless=args.headless,
        ),
    )
    robot.connect()

    step_delay = (1.0 / dataset.fps / args.rate) if args.real_time else 0.0

    try:
        for sequence_index, episode_index in enumerate(args.episodes):
            actions = actions_by_episode[episode_index]
            log.info("Replaying episode %d (%d action frame(s))", episode_index, len(actions))
            robot.reset(seed=args.seed + episode_index)

            completed_steps = 0
            for step_index, action in enumerate(actions):
                step_started_at = time.monotonic()
                robot.send_action(action)
                completed_steps += 1

                if robot.last_terminated or robot.last_truncated:
                    if step_index < len(actions) - 1:
                        log.warning(
                            "Environment ended after %d/%d replay steps for episode %d.",
                            step_index + 1,
                            len(actions),
                            episode_index,
                        )
                    break

                if step_delay > 0.0:
                    elapsed = time.monotonic() - step_started_at
                    time.sleep(max(0.0, step_delay - elapsed))

            log.info(
                "Replay complete: episode %d (%d/%d), %d steps",
                episode_index,
                sequence_index + 1,
                len(args.episodes),
                completed_steps,
            )
    except KeyboardInterrupt:
        log.info("Replay interrupted.")
    finally:
        robot.disconnect()

    log.info("Replay finished.")


if __name__ == "__main__":
    main()
