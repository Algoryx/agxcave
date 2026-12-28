from __future__ import annotations

import argparse
import copy
import functools
import json
import logging
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast, get_args

import gymnasium as gym
import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, recompute_stats
from lerobot.datasets.io_utils import load_stats
from numpy.typing import NDArray
from tqdm import tqdm

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_term_cfg import ActionBounds
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    TaskSpaceActionCfg,
    TaskSpacePoseActionCfg,
    TiltFrame,
)
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.lerobot.convert_spaces import (
    FromJointSpaceConverter,
    FromTaskSpaceConverter,
    UnrepresentableRotationError,
    create_action_space_converter,
)
from agxcave.agxrl.lerobot.dataset_utils import WriteMode, ensure_output_path

logger = logging.getLogger("eval_diffusion")

EE_ACTION_NAMES = [
    "ee_position_x",
    "ee_position_y",
    "ee_position_z",
    "ee_rotation_x",
    "ee_rotation_y",
    "ee_rotation_z",
]
DEFAULT_ACTION_OFFSET = 0.0
DEFAULT_ACTION_SCALE = 1.0

OPERATIONS = [
    "ee_to_joint",
    "joint_to_ee",
    "abs_to_rel",
    "rel_to_abs",
]

OPERATIONS_NEED_STATE_INFO = (
    "ee_to_joint",
    "abs_to_rel",
    "rel_to_abs",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a new dataset with a converted action space.")
    p.add_argument(
        "--task",
        type=str,
        default=None,
        help=(
            "AGX Cave task used to interpret the source dataset (e.g., agxcave/Wara-Challenge-Task-Space-v1). "
            "Defaults to the source dataset's 'robot_type' metadata."
        ),
    )
    p.add_argument(
        "--task-new-dataset",
        type=str,
        default=None,
        help=(
            "AGX Cave task for the converted dataset. Provides the target action-term scale and offset "
            "and sets the new dataset's 'robot_type' metadata. For abs_to_rel pose conversions, "
            "it also determines the target tilt frame and rotation action bounds."
        ),
    )
    p.add_argument("--dataset-id", required=True, help="Source dataset repo_id to convert.")
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets"),
        help="Base dir where datasets are stored",
    )
    p.add_argument("--new-dataset-id", required=True, help="Output dataset repo_id for the converted dataset.")
    p.add_argument(
        "--on-exist",
        choices=get_args(WriteMode),
        default="error",
        help="What to do if the converted dataset path already exists.",
    )
    p.add_argument(
        "--converted-scale",
        nargs="+",
        default=None,
        help=(
            "Scaling applied to the converted action space: one value or one per joint. "
            f"Falls back to --task-new-dataset, then default={DEFAULT_ACTION_SCALE}."
        ),
    )
    p.add_argument(
        "--converted-offset",
        nargs="+",
        default=None,
        help=(
            "Offset applied to the converted action space: one value or one per joint. "
            f"Falls back to --task-new-dataset, then default={DEFAULT_ACTION_OFFSET}."
        ),
    )
    p.add_argument(
        "--source-action-term",
        type=str,
        default="arm_action",
        help=(
            "Name of the source task action term to convert. It must be a task-space term for "
            "ee_to_joint or a joint-action term for joint_to_ee. Default: arm_action."
        ),
    )
    p.add_argument(
        "--state-feature",
        type=str,
        default="observation.state",
        help=(
            "Name of the feature in the source dataset which contains the joint positions. Defaults to 'observation.state'."
        ),
    )
    p.add_argument(
        "--operation",
        choices=OPERATIONS,
        required=True,
        help="Action-space transformation to apply",
    )
    p.add_argument(
        "--drop-failed-episodes",
        action="store_true",
        help="Drop entire episodes that contain frames whose action conversion fails.",
    )
    p.add_argument(
        "--joint-position-mode",
        choices=["rel_init", "absolute"],
        default="absolute",
        help=(
            "Coordinate space of observation.state used to derive the current end-effector pose and as the "
            "IK initial guess: "
            "rel_init for joint positions relative to the robot's initial pose, "
            "or absolute for absolute joint positions. Defaults to absolute."
        ),
    )

    return p.parse_args()


def _resolve_processor(
    converter: FromTaskSpaceConverter | FromJointSpaceConverter,
    operation: str,
    *,
    target_tilt_frame: TiltFrame | None = None,
    target_action_bounds: ActionBounds | None = None,
) -> Callable:
    if operation == "ee_to_joint":
        if not isinstance(converter, FromTaskSpaceConverter):
            raise RuntimeError("Source actions are in joint space and cannot be converted from task space.")
        return converter.transform_action_space
    if operation == "joint_to_ee":
        if not isinstance(converter, FromJointSpaceConverter):
            raise RuntimeError("Source actions are in task space and cannot be converted from joint space.")
        return converter.transform_action_space
    if operation == "abs_to_rel":
        if isinstance(converter, FromTaskSpaceConverter) and (
            target_tilt_frame is not None or target_action_bounds is not None
        ):
            return functools.partial(
                converter.absolute_to_relative_action,
                target_tilt_frame=target_tilt_frame,
                target_action_bounds=target_action_bounds,
            )
        return converter.absolute_to_relative_action
    if operation == "rel_to_abs":
        return converter.relative_to_absolute_action
    else:
        raise ValueError(f"Operation {operation} is not a valid choice.")


def _joint_position_seed_type(position_mode: str) -> str:
    if position_mode == "rel_init":
        return "rel_init_joint_pos"
    if position_mode == "absolute":
        return "joint_pos"
    raise ValueError(f"Unsupported joint-position mode: {position_mode!r}.")


def _resolve_action_term_slice(action_manager, action_term: str) -> slice:
    term_names = list(action_manager.active_terms)
    term_dimensions = list(action_manager.action_term_dim)
    if action_term not in term_names:
        raise ValueError(f"Action term {action_term!r} is not active. Active terms: {term_names}.")
    term_index = term_names.index(action_term)
    start = sum(term_dimensions[:term_index])
    return slice(start, start + term_dimensions[term_index])


def _validate_action_layout(features: dict, action_manager) -> None:
    dataset_shape = tuple(features["action"]["shape"])
    expected_shape = (action_manager.total_action_dim,)
    if dataset_shape != expected_shape:
        raise ValueError(
            f"Dataset action shape {dataset_shape} does not match source task action shape {expected_shape}."
        )


def _converted_action_term_dim(
    converter: FromTaskSpaceConverter | FromJointSpaceConverter,
    operation: str,
) -> int:
    if operation == "ee_to_joint":
        return len(converter.joint_names)
    if operation == "joint_to_ee":
        return len(EE_ACTION_NAMES)
    if operation in {"abs_to_rel", "rel_to_abs"}:
        return converter.action_dim
    raise ValueError(f"Operation {operation} is not a valid choice. Valid choices: {OPERATIONS}")


def _process_action_term(
    action: Sequence,
    context: Sequence | None = None,
    *,
    processor: Callable,
    source_action_slice: slice,
    converted_action_slice: slice,
    init_guess_type: str = "joint_pos",
) -> list | None:
    action = list(action)
    selected_action = action[source_action_slice]
    selected_context = context
    if context is not None and init_guess_type == "action":
        selected_context = context[converted_action_slice]

    if selected_context is None:
        converted_action = processor(selected_action, init_guess_type=init_guess_type)
    else:
        converted_action = processor(selected_action, selected_context, init_guess_type=init_guess_type)
    if converted_action is None:
        return None

    return [
        *action[: source_action_slice.start],
        *converted_action,
        *action[source_action_slice.stop :],
    ]


def _converted_features(
    features: dict,
    converter: FromTaskSpaceConverter | FromJointSpaceConverter,
    operation: str,
    source_action_slice: slice,
) -> dict:
    converted = copy.deepcopy(features)
    action_feature = converted["action"]
    input_action_names = list(action_feature["names"])

    if operation == "joint_to_ee":
        converted_names = EE_ACTION_NAMES
    elif operation == "ee_to_joint":
        converted_names = list(converter.joint_names)
    elif operation in {"abs_to_rel", "rel_to_abs"}:
        converted_names = input_action_names[source_action_slice]
    else:
        raise ValueError(f"Operation {operation} is not a valid choice. Valid choices: {OPERATIONS}")

    action_feature["names"] = [
        *input_action_names[: source_action_slice.start],
        *converted_names,
        *input_action_names[source_action_slice.stop :],
    ]
    action_feature["shape"] = [len(action_feature["names"])]
    return converted


def _replace_dataset_features(dataset_root: Path, features: dict, robot_type: str | None) -> None:
    info_path = dataset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"] = features
    if robot_type is not None:
        info["robot_type"] = robot_type
    info_path.write_text(json.dumps(info, indent=4) + "\n")


def _validate_distinct_dataset_paths(source_root: Path, output_root: Path) -> None:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if source_root == output_root or source_root.is_relative_to(output_root) or output_root.is_relative_to(source_root):
        raise ValueError(
            f"Source and output dataset paths must not overlap: source={source_root}, output={output_root}."
        )


def _warn_if_target_task_is_missing(target_task: str | None, source_task: str, operation: str) -> None:
    if target_task is not None:
        return
    logger.warning(
        "--task-new-dataset was not supplied for %s; output metadata will retain the source robot_type %r "
        "even though the action semantics changed. The converted dataset may not be directly replayable with "
        "that task.",
        operation,
        source_task,
    )


def _warn_if_source_action_is_relative(source_action_cfg, source_action_term: str, operation: str) -> None:
    if operation not in {"ee_to_joint", "joint_to_ee"}:
        return
    if not isinstance(source_action_cfg, TaskSpaceActionCfg) or not source_action_cfg.use_relative_targets:
        return

    logger.warning(
        "Source action term %r uses relative task-space targets, but %s expects absolute task-space actions. "
        "The source actions will be interpreted as absolute targets during conversion. This is okay if the "
        "action term was converted to absolute actions but the dataset metadata was not updated.",
        source_action_term,
        operation,
    )


def _warn_if_previous_action_observations(features: dict) -> None:
    # AGX Cave records vector components as <observation term>_<index>.
    history_names = {"actions_0", "last_action_0", "last_actions_0"}
    history_features = [
        key
        for key, feature in features.items()
        if key.startswith("observation.")
        and (key == "observation.action_history" or history_names.intersection(feature.get("names") or ()))
    ]
    if history_features:
        logger.warning(
            "Previous-action observations in %s will remain in the source action space. "
            "Remove them or exclude the affected features from policy inputs before training on the converted dataset. "
            "See the LeRobot guide for temporal sampling with delta_timestamps.",
            ", ".join(history_features),
        )


def _parse_new_action_space_from_task(
    task_name: str,
    source_action_term: str,
    operation: str,
    source_action_cfg,
    converted_action_scale: float | Sequence[float] | None,
    converted_action_offset: float | Sequence[float] | None,
) -> tuple[
    float | Sequence[float] | None,
    float | Sequence[float] | None,
    TiltFrame | None,
    ActionBounds | None,
]:
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    env_cfg_new_dataset = parse_env_cfg(task_name, device="cpu", headless=True)
    arm_action = getattr(env_cfg_new_dataset.actions, source_action_term, None)
    if arm_action is None:
        raise ValueError(f"Could not find action term '{source_action_term}' in config for '{task_name}.'")

    if operation == "ee_to_joint" and not isinstance(arm_action, JointPositionActionCfg):
        raise ValueError(f"ee_to_joint requires a JointPositionActionCfg target, got {type(arm_action).__name__}.")
    if operation == "joint_to_ee" and not isinstance(arm_action, TaskSpacePoseActionCfg):
        raise ValueError(f"joint_to_ee requires a TaskSpacePoseActionCfg target, got {type(arm_action).__name__}.")
    if operation in {"abs_to_rel", "rel_to_abs"}:
        if type(arm_action) is not type(source_action_cfg):
            raise ValueError(
                f"{operation} requires matching source and target action config types, got "
                f"{type(source_action_cfg).__name__} and {type(arm_action).__name__}."
            )
        source_joint_names = getattr(source_action_cfg, "joint_names", None)
        target_joint_names = getattr(arm_action, "joint_names", None)
        if (
            source_joint_names is not None
            and target_joint_names is not None
            and len(source_joint_names) != len(target_joint_names)
        ):
            raise ValueError(
                f"{operation} requires matching source and target action dimensions, got "
                f"{len(source_joint_names)} and {len(target_joint_names)}."
            )

    if converted_action_scale is None:
        converted_action_scale = getattr(arm_action, "scale", None)
        if type(converted_action_scale) is dict:
            converted_action_scale = list(converted_action_scale.values())

    if converted_action_offset is None:
        converted_action_offset = getattr(arm_action, "offset", None)
        if type(converted_action_offset) is dict:
            converted_action_offset = list(converted_action_offset.values())
    if isinstance(arm_action, TaskSpacePoseActionCfg):
        return converted_action_scale, converted_action_offset, arm_action.tilt_frame, arm_action.action_bounds
    return converted_action_scale, converted_action_offset, None, None


def _convert_action(
    action: Sequence | NDArray | float,
    action_processor: Callable,
    last_converted_action: Sequence | float | None,
    state: Sequence | NDArray | None,
    episode_index: int,
    last_episode_index: int | None,
    use_last_converted_action_as_seed: bool = False,
    use_state: bool = True,
) -> Sequence | float | None:
    converted_action = None

    if use_last_converted_action_as_seed and last_converted_action is not None and last_episode_index == episode_index:
        converted_action = action_processor(
            action,
            last_converted_action,
            init_guess_type="action",
        )

    if converted_action is None and use_state:
        converted_action = action_processor(action, state)

    if converted_action is None:
        converted_action = action_processor(action)

    return converted_action


def _rewrite_action_parquets(
    dataset_root: Path,
    action_processor: Callable,
    expected_action_dim: int,
    *,
    drop_failed_episodes: bool = False,
    use_last_converted_action_as_seed: bool = False,
    use_state: bool = True,
    state_feature: str = "observation.state",
) -> set[int]:
    parquet_paths = sorted((dataset_root / "data").glob("*/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")

    failed_episodes = set()
    for parquet_path in tqdm(parquet_paths, desc="Converting action parquets"):
        df = pd.read_parquet(parquet_path)
        converted_actions = []
        converted_action = None
        last_converted_action = None
        last_episode_index = None
        columns = ["index", "episode_index", "action"]
        if use_state:
            columns.append(state_feature)

        for values in zip(*(df[column] for column in columns), strict=True):
            if use_state:
                index, episode_index, action, state = values
            else:
                index, episode_index, action = values
                state = None
            episode_index = int(episode_index)
            action = np.atleast_1d(action)
            if state is not None:
                state = np.atleast_1d(state)

            failure_reason = "Ensure the source action is reachable by the target action space."
            try:
                converted_action = _convert_action(
                    action=action,
                    action_processor=action_processor,
                    last_converted_action=last_converted_action,
                    state=state,
                    episode_index=episode_index,
                    last_episode_index=last_episode_index,
                    use_last_converted_action_as_seed=use_last_converted_action_as_seed,
                    use_state=use_state,
                )
            except UnrepresentableRotationError as exc:
                # The recorded pose is essential to abs_to_rel; retrying with the reset pose could hide the error.
                converted_action = None
                failure_reason = str(exc)

            if converted_action is None:
                if not drop_failed_episodes:
                    raise RuntimeError(f"Action conversion failed for dataset frame index {index}. {failure_reason}")
                failed_episodes.add(int(episode_index))
                logger.warning(
                    "Action conversion failed for dataset frame index %s; episode %s will be dropped. %s",
                    index,
                    episode_index,
                    failure_reason,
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
            last_episode_index = episode_index

        if expected_action_dim == 1:
            df["action"] = np.asarray(converted_actions, dtype=np.float32).reshape(-1)
        else:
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


def _recompute_converted_stats(dataset_root: Path, repo_id: str) -> None:
    dataset = LeRobotDataset(repo_id=repo_id, root=dataset_root)
    dataset.meta.stats = load_stats(dataset_root)
    recompute_stats(dataset, skip_image_video=True)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    import agxcave.agxtasks  # noqa: F401 - register tasks

    ds_root = args.dataset_root / Path(args.dataset_id)
    requested_output_root = args.dataset_root / Path(args.new_dataset_id)
    _validate_distinct_dataset_paths(ds_root, requested_output_root)
    original_ds = LeRobotDataset(repo_id=args.dataset_id, root=str(ds_root))
    _warn_if_previous_action_observations(original_ds.meta.features)
    agxcave_task = args.task if args.task is not None else original_ds.meta.info.get("robot_type")
    if type(agxcave_task) is not str:
        raise ValueError(
            f"Task name must be string, got {type(agxcave_task)}. Please enter a valid task with the --task argument."
        )
    _warn_if_target_task_is_missing(args.task_new_dataset, agxcave_task, args.operation)

    cfg = parse_env_cfg(agxcave_task, device="cpu", headless=True)
    source_action_cfg = getattr(cfg.actions, args.source_action_term, None)
    _warn_if_source_action_is_relative(source_action_cfg, args.source_action_term, args.operation)
    converted_action_scale = args.converted_scale
    converted_action_offset = args.converted_offset
    target_tilt_frame = None
    target_action_bounds = None
    if args.task_new_dataset is not None:
        converted_action_scale, converted_action_offset, target_tilt_frame, target_action_bounds = (
            _parse_new_action_space_from_task(
                args.task_new_dataset,
                args.source_action_term,
                args.operation,
                source_action_cfg,
                converted_action_scale,
                converted_action_offset,
            )
        )

    converted_action_scale = converted_action_scale or DEFAULT_ACTION_SCALE
    converted_action_offset = converted_action_offset or DEFAULT_ACTION_OFFSET

    env = gym.make(agxcave_task, cfg=cfg, agx_args=[])

    try:
        env.reset()
        man_env = cast(ManagerBasedEnv, env.unwrapped)
        converter = create_action_space_converter(
            task=agxcave_task,
            env=man_env,
            action_term=args.source_action_term,
            converted_action_scale=converted_action_scale,
            converted_action_offset=converted_action_offset,
        )
        converter_processor = _resolve_processor(
            converter, args.operation, target_tilt_frame=target_tilt_frame, target_action_bounds=target_action_bounds
        )
        action_manager = man_env.action_manager
        _validate_action_layout(original_ds.meta.features, action_manager)
        source_action_slice = _resolve_action_term_slice(action_manager, args.source_action_term)
        source_action_dim = source_action_slice.stop - source_action_slice.start
        if source_action_dim != converter.action_dim:
            raise RuntimeError(
                f"Action manager reports dimension {source_action_dim} for {args.source_action_term!r}, "
                f"but its converter expects {converter.action_dim}."
            )
        converted_action_slice = slice(
            source_action_slice.start,
            source_action_slice.start + _converted_action_term_dim(converter, args.operation),
        )
        features = _converted_features(
            original_ds.meta.features,
            converter,
            args.operation,
            source_action_slice,
        )
        output_root = ensure_output_path(args.dataset_root, args.new_dataset_id, on_exist=args.on_exist)
        if args.on_exist == "append":
            raise ValueError("--on-exist append is not supported when converting a complete dataset.")
        shutil.copytree(ds_root, output_root)
        _replace_dataset_features(output_root, features, args.task_new_dataset)
        action_processor = functools.partial(
            _process_action_term,
            processor=converter_processor,
            source_action_slice=source_action_slice,
            converted_action_slice=converted_action_slice,
        )

        use_state = args.operation in OPERATIONS_NEED_STATE_INFO
        if use_state:
            init_guess_type = _joint_position_seed_type(args.joint_position_mode)
            action_processor = functools.partial(action_processor, init_guess_type=init_guess_type)
            if original_ds.meta.features.get(args.state_feature) is None:
                raise ValueError(
                    f"{args.operation} requires a feature with joint positions. Supply with --state-feature."
                )

        failed_episodes = _rewrite_action_parquets(
            output_root,
            action_processor,
            expected_action_dim=features["action"]["shape"][0],
            drop_failed_episodes=args.drop_failed_episodes,
            use_last_converted_action_as_seed=(args.operation == "ee_to_joint"),
            use_state=use_state,
            state_feature=args.state_feature,
        )
        _drop_failed_episodes(output_root, args.new_dataset_id, failed_episodes)

        _recompute_converted_stats(output_root, args.new_dataset_id)
        logger.info("New dataset has been created: %s", output_root)
    finally:
        env.close()


if __name__ == "__main__":
    main()
