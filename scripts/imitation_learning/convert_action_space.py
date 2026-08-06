from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Callable, get_args

import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, recompute_stats
from tqdm import tqdm

from agxcave.agxrl.lerobot.dataset_utils import WriteMode, ensure_output_path

logger = logging.getLogger("eval_diffusion")

EE_ACTION_NAMES = [
    "ee_position_x",
    "ee_position_y",
    "ee_position_z",
    "ee_rotation_x",
    "ee_rotation_y",
    "ee_rotation_z",
    "ee_rotation_w",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a new dataset with a converted task_space.")
    p.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task name (e.g., agxcave/Trenching-Vision-Easy-v0) for dataset. If not provided, will use 'robot_type' from dataset metadata.",
    )
    p.add_argument("--dataset_id", required=True, help="Dataset repo_id used for training")
    p.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("datasets"),
        help="Base dir where datasets are stored",
    )
    p.add_argument("--new_dataset_id", required=True, help="Dataset repo_id used for training")
    p.add_argument(
        "--on_exist",
        "--on-exist",
        dest="on_exist",
        choices=get_args(WriteMode),
        default="error",
        help="What to do if the converted dataset path already exists.",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed used when creating the AGXCave robot.")
    p.add_argument(
        "--operation",
        choices=["ee_to_joint", "joint_to_ee"],
        required=True,
        help="Input device used when --control=human.",
    )
    p.add_argument(
        "--drop-failed-episodes",
        action="store_true",
        help="Drop entire episodes that contain frames whose action conversion fails.",
    )

    return p.parse_args()


def _resolve_processor(robot, operation) -> Callable:
    if operation == "ee_to_joint":
        return robot.ee_to_joint_space
    if operation == "joint_to_ee":
        return robot.joint_space_to_ee
    else:
        raise ValueError(f"Operation {operation} is not a valid choice.")


def _converted_features(features: dict, robot, operation: str) -> dict:
    converted = copy.deepcopy(features)
    action_feature = converted["action"]
    input_action_names = list(action_feature["names"])

    if operation == "joint_to_ee":
        extra_names = input_action_names[len(robot._chain_joint_names()) :]
        action_feature["names"] = EE_ACTION_NAMES + extra_names
    elif operation == "ee_to_joint":
        extra_names = input_action_names[len(EE_ACTION_NAMES) :]
        action_feature["names"] = list(robot._chain_joint_names()) + extra_names
    else:
        raise ValueError(f"Operation {operation} is not a valid choice.")

    action_feature["shape"] = [len(action_feature["names"])]
    return converted


def _replace_dataset_features(dataset_root: Path, features: dict) -> None:
    info_path = dataset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"] = features
    info_path.write_text(json.dumps(info, indent=4) + "\n")


def _rewrite_action_parquets(
    dataset_root: Path,
    action_processor: Callable,
    expected_action_dim: int,
    *,
    drop_failed_episodes: bool = False,
) -> set[int]:
    parquet_paths = sorted((dataset_root / "data").glob("*/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")

    failed_episodes = set()
    for parquet_path in tqdm(parquet_paths, desc="Converting action parquets"):
        df = pd.read_parquet(parquet_path)
        converted_actions = []
        last_converted_action = None
        for index, episode_index, action, state in zip(
            df["index"], df["episode_index"], df["action"], df["observation.state"], strict=True
        ):
            temp_test = state[:8] + [0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04]
            converted_action = action_processor(action, init_guess=temp_test)

            if converted_action is None and last_converted_action is not None:
                converted_action = action_processor(action, init_guess=last_converted_action)

            if converted_action is None:
                converted_action = action_processor(action)

            if converted_action is None:
                if not drop_failed_episodes:
                    raise RuntimeError(f"Action conversion failed for dataset frame index {index}.")
                failed_episodes.add(int(episode_index))
                logger.warning(
                    "Action conversion failed for dataset frame index %s; episode %s will be dropped.",
                    index,
                    episode_index,
                )
                converted_actions.append(np.zeros(expected_action_dim, dtype=np.float32).tolist())
                continue

            action_array = np.asarray(converted_action, dtype=np.float32)
            if action_array.shape != (expected_action_dim,):
                if not drop_failed_episodes:
                    raise ValueError(
                        f"Expected converted action for dataset frame index {index} to have shape "
                        f"({expected_action_dim},), got {action_array.shape}."
                    )
                failed_episodes.add(int(episode_index))
                logger.warning(
                    "Converted action for dataset frame index %s had shape %s; episode %s will be dropped.",
                    index,
                    action_array.shape,
                    episode_index,
                )
                converted_actions.append(np.zeros(expected_action_dim, dtype=np.float32).tolist())
                continue
            converted_actions.append(action_array.tolist())
            last_converted_action = converted_action

        df["action"] = pd.Series(converted_actions, dtype=object)
        df.to_parquet(parquet_path, index=False)

    return failed_episodes


def _drop_failed_episodes(dataset_root: Path, repo_id: str, failed_episodes: set[int]) -> None:
    if not failed_episodes:
        return

    logger.info("Dropping %d failed episode(s): %s", len(failed_episodes), sorted(failed_episodes))
    dataset = LeRobotDataset(repo_id=repo_id, root=str(dataset_root))
    with tempfile.TemporaryDirectory(prefix=f"{dataset_root.name}_drop_failed_", dir=dataset_root.parent) as tmp:
        staging_root = Path(tmp) / dataset_root.name
        delete_episodes(
            dataset,
            episode_indices=sorted(failed_episodes),
            output_dir=staging_root,
            repo_id=repo_id,
        )
        shutil.rmtree(dataset_root)
        shutil.move(str(staging_root), str(dataset_root))


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, "INFO"),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    import agxcave.agxtasks  # noqa: F401 - register tasks
    from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig

    ds_root = args.dataset_root / Path(args.dataset_id)
    original_ds = LeRobotDataset(repo_id=args.dataset_id, root=str(ds_root))
    # meta = LeRobotDatasetMetadata(repo_id=args.dataset_id, root=str(ds_root))
    agxcave_task = args.task if args.task is not None else original_ds.meta.info.get("robot_type")
    if type(agxcave_task) is not str:
        raise ValueError(
            f"Task name must be string, got {type(agxcave_task)}. Please enter a valid task with the --task argument."
        )

    input_features = [key for key in original_ds.meta.features.keys() if key.startswith("observation")]
    output_features = [key for key in original_ds.meta.features.keys() if key.startswith("action")]

    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            task=agxcave_task,
            dataset_id=args.dataset_id,
            dataset_root=args.dataset_root,
            seed=args.seed,
            agx_args=[],
            input_features=input_features,
            output_features=output_features,
            headless=True,
        ),
    )
    robot.connect()
    robot.reset()

    try:
        features = _converted_features(original_ds.meta.features, robot, args.operation)
        output_root = ensure_output_path(args.dataset_root, args.new_dataset_id, on_exist=args.on_exist)
        if args.on_exist == "append":
            raise ValueError("--on-exist append is not supported when converting a complete dataset.")
        shutil.copytree(ds_root, output_root)
        _replace_dataset_features(output_root, features)
        action_processor = _resolve_processor(robot, args.operation)
        failed_episodes = _rewrite_action_parquets(
            output_root,
            action_processor,
            expected_action_dim=features["action"]["shape"][0],
            drop_failed_episodes=args.drop_failed_episodes,
        )
        _drop_failed_episodes(output_root, args.new_dataset_id, failed_episodes)

        new_ds = LeRobotDataset(repo_id=args.new_dataset_id, root=str(output_root))
        recompute_stats(new_ds, skip_image_video=True)
        logger.info("New dataset has been created: %s", output_root)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
