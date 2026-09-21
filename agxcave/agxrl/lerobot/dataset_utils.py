# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com


"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from __future__ import annotations

import importlib
import logging
import shutil
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import gymnasium as gym
import numpy as np
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.feature_utils import features_equal_for_merge
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.utils.constants import ACTION, DEFAULT_FEATURES, OBS_STR

if TYPE_CHECKING:
    from agxcave.agxenvs.managers.action_manager import ActionManager
    from agxcave.agxenvs.managers.observation_manager import ObservationManager
    from agxcave.agxrl.lerobot.collectors import ControlMode


logger = logging.getLogger(__name__)
WriteMode = Literal["append", "overwrite", "error"]
ACTION_ACCEPTANCE_ANNOTATION = "annotation.action_was_accepted"


def get_features_from_env(
    env,
    image_type: Literal["image", "video"] = "image",
    *,
    include_action_acceptance_annotation: bool = False,
) -> dict[str, dict[str, Any]]:
    """Extract feature definitions from the AGX Cave environment for LeRobot.

    Uses the ObservationManager to infer shapes and types to avoid runtime heuristics.

    Args:
        env: AGX Cave environment with observation_space and action_space
        image_type: LeRobot storage type for image observations.
        include_action_acceptance_annotation: Add the optional controller-acceptance annotation.

    Returns:
        Dictionary of feature definitions compatible with LeRobot dataset format
    """

    obs_mgr: ObservationManager = env.unwrapped.observation_manager
    action_mgr: ActionManager = env.unwrapped.action_manager
    action_space = env.action_space

    features: dict[str, dict[str, Any]] = {}

    # Observation features
    # go through keys of group names aand values are list of names of the terms
    for group, terms in obs_mgr.active_terms.items():
        term_shapes = obs_mgr.group_obs_term_dim[group]
        concat = obs_mgr.group_obs_concatenate[group]

        # handle the case where one group has sever terms but all terms should be concatenated
        if concat:
            names = []
            for i, shape in enumerate(term_shapes):
                names.extend([f"{terms[i]}_{j}" for j in range(shape[-1])])
            features[f"observation.{group}"] = {
                "dtype": "float32",
                "shape": obs_mgr.group_obs_dim[group],
                "names": names,
            }
        # Group with terms that should not be concatenated, like different cameras:
        # TODO handle rgbd, depth, and other terms that should not be concaternated?
        else:
            # go through the names of the terms
            for term, shp in zip(terms, term_shapes):
                # handle the case of rgb image
                if len(shp) == 3:
                    features[f"observation.{group}.{term}"] = {
                        "dtype": image_type,
                        "shape": shp,
                        "names": ["channel", "height", "width"],
                    }

    # Action features
    # TODO support other action spaces than Box
    if isinstance(action_space, gym.spaces.Box):
        term_names = action_mgr.active_terms
        term_dims = action_mgr.action_term_dim
        expanded_names = []
        for term_name, dim in zip(term_names, term_dims):
            if dim == 1:
                expanded_names.append(term_name)
            else:
                expanded_names.extend(f"{term_name}_{idx}" for idx in range(dim))
        features["action"] = {
            "dtype": "float32",
            "shape": (action_mgr.total_action_dim,),
            "names": expanded_names,
        }
    else:
        raise NotImplementedError(f"Only Box space supported, got type: {type(action_space).__name__}.")

    if include_action_acceptance_annotation:
        features[ACTION_ACCEPTANCE_ANNOTATION] = {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        }

    return features


def prepare_obs_for_lerobot(obs: dict, features: dict) -> dict:
    lerobot_obs = {}
    for obs_key, obs_val in obs.items():
        # make sure the observation exists among the observation features
        for feat_key in features:
            if feat_key.startswith(OBS_STR) and obs_key in feat_key:
                break
        else:
            continue

        # non concatenated terms
        if isinstance(obs_val, dict):
            for kk, vv in obs_val.items():
                # For images, LeRobot expects top-level keys like "rgb" or "cam_wrist".
                # It also assumes we have HWC and not CHW
                lerobot_obs[kk] = vv.permute(1, 2, 0).contiguous().numpy()
        else:
            lerobot_key = f"observation.{obs_key}"
            feature_dict = features[lerobot_key]
            for i, name in enumerate(feature_dict["names"]):
                lerobot_obs[name] = obs_val[0, i].numpy()
    return lerobot_obs


def prepare_act_for_lerobot(action: np.ndarray, features: dict) -> dict:
    lerobot_act = {}
    for i, name in enumerate(features[ACTION]["names"]):
        lerobot_act[name] = action[i]
    return lerobot_act


def ensure_output_path(root: Path, repo_id: str, *, on_exist: WriteMode = "error") -> Path:
    """
    Return the dataset dir <root>/<repo_id>. Behavior if it already exists:
      - 'append'    -> add episodes/chunks
      - 'overwrite' -> delete and recreate
      - 'error'     -> raise FileExistsError
    """
    out = root / Path(repo_id)  # allow nested repo_ids like 'agx/run1'
    if out.exists():
        if on_exist == "overwrite":
            logger.warning("Overwriting existing dataset directory: %s", out)
            shutil.rmtree(out)
        elif on_exist == "append":
            # no touching existing files
            logger.info("Appending to existing dataset directory: %s", out)
        else:
            raise FileExistsError(
                f"Dataset directory exists: {out}. " + "Use --on-exist append/overwrite or change --dataset-id."
            )
    else:
        logger.info("Dataset directory will be created at first write: %s", out)
    return out


def keep_only_max_steps_termination(cfg, max_steps: int | None):
    terms = getattr(cfg, "terminations", None)
    if terms is None:
        raise TypeError("cfg.terminations must be a dataclass instance")

    disabled = []
    for f in fields(terms):
        name = f.name
        if name != "max_steps":
            setattr(terms, name, None)
            disabled.append(name)

    if max_steps is not None:
        ms = getattr(terms, "max_steps", None)
        if ms is None:
            raise ValueError("max_steps termination is missing or None, cannot overrride it.")

        if not hasattr(ms, "params") or "limit" not in ms.params:
            raise TypeError("max_steps must have a params dict containing the key 'limit'.")

        ms.params["limit"] = max_steps
        logger.info("Set max_steps limit to %s", max_steps)

    logger.info(f"Disabled terminations (keeping only max_steps): {', '.join(disabled)}")

    return cfg


def apply_teleoperation(cfg, task, teleop_device):
    teleop_entry = gym.spec(task).kwargs.get("teleoperation_cfg_entry_point")
    if not teleop_entry:
        raise RuntimeError(f"No teleoperation config for task: {task}")

    teleop_mod = importlib.import_module(teleop_entry)
    fn = getattr(teleop_mod, "create_env_cfg_with_teleoperation", None)
    if fn is None:
        raise RuntimeError("Teleoperation module missing 'create_env_cfg_with_teleoperation'")

    cfg = fn(cfg, teleop_device)
    return cfg


def create_env(
    task: str,
    control: ControlMode,
    teleop_device: str | None = None,
    headless: bool = False,
    render_interval: int = 1,
    agx_args: list[str] | None = None,
    clear_screen_text: bool = True,
    keep_only_max_steps: bool = True,
    max_steps: int | None = None,
) -> gym.Env:
    """
    Create a ManagerBasedEnv with teleoperation enabled (keyboard/joystick).
    Assumes the task registers a teleoperation config entry point.
    """
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    logger.info("Creating environment: %s", task)
    cfg = parse_env_cfg(task, device="cpu", headless=headless, render_interval=render_interval)

    if control == "human":
        if teleop_device is None:
            raise ValueError("teleop_device must be provided when control='human'")
        cfg = apply_teleoperation(cfg, task, teleop_device)
    if clear_screen_text:
        # reduce overhead
        cfg.scene.scene_decorator.actions_to_screen = False
        cfg.scene.scene_decorator.observations_to_screen = False
        cfg.scene.scene_decorator.rewards_to_screen = False

    if keep_only_max_steps:
        cfg = keep_only_max_steps_termination(cfg, max_steps)

    return gym.make(task, cfg=cfg, agx_args=agx_args if agx_args is not None else [])


def create_or_open_dataset(
    *,
    repo_id: str,
    fps: int,
    features: dict[str, Any],
    output_root: Path,
    robot_type: str = "agx_excavator",
    use_videos: bool = True,
    image_writer_processes: int = 0,
    image_writer_threads: int = 0,
    batch_encoding_size: int = 1,
    on_exist: WriteMode = "error",
) -> LeRobotDataset:
    """
    Create or open a LeRobot dataset depending on `on_exist`.
    - overwrite/new -> create()
    - append on existing -> resume()
    - append on missing -> create()
    """
    logger.info("Preparing LeRobot dataset: repo_id=%s, root=%s (mode=%s)", repo_id, output_root, on_exist)

    exists = output_root.exists()
    if on_exist == "append" and exists:
        metadata = LeRobotDatasetMetadata(repo_id=repo_id, root=str(output_root))
        requested_features = {**features, **DEFAULT_FEATURES}
        existing_features = metadata.features
        if not features_equal_for_merge(requested_features, existing_features):
            requested_keys = set(requested_features)
            existing_keys = set(existing_features)
            changed = sorted(
                key
                for key in requested_keys & existing_keys
                if not features_equal_for_merge(
                    {key: requested_features[key]},
                    {key: existing_features[key]},
                )
            )
            raise ValueError(
                "Cannot append to a dataset with a different feature schema. "
                f"Missing from requested schema: {sorted(existing_keys - requested_keys)}. "
                f"Additional requested features: {sorted(requested_keys - existing_keys)}. "
                f"Changed feature definitions: {changed}. Use matching collection options or choose a new dataset ID."
            )
        # open existing dataset for appending
        return LeRobotDataset.resume(repo_id=repo_id, root=str(output_root))

    # create dataset (either overwrite/new, or append on a new path)
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=str(output_root),
        robot_type=robot_type,
        use_videos=use_videos,
        image_writer_processes=image_writer_processes,
        image_writer_threads=image_writer_threads,
        batch_encoding_size=batch_encoding_size,
    )


def merge_into_output_dataset(
    output_root: Path,
    repo_id: str,
    datasets: list[LeRobotDataset],
    on_exist: WriteMode = "error",
    concatenate_data: bool = True,
    concatenate_videos: bool = True,
) -> LeRobotDataset:
    """Merge datasets into the output dataset.

    Creates a new output dataset by merging the provided datasets. If
    ``on_exist`` is ``"append"``, the existing output dataset is first
    included in the merge, effectively appending the new data to it. The merge
    is performed in a temporary staging directory before replacing the original
    dataset.
    """

    append_existing = on_exist == "append" and output_root.exists()

    if append_existing:
        with tempfile.TemporaryDirectory(
            prefix=f"{output_root.name}_aggregate_", dir=output_root.parent
        ) as staging_dir:
            staging_root = Path(staging_dir) / output_root.name
            existing_dataset = LeRobotDataset(
                repo_id=repo_id,
                root=output_root,
            )
            merged_dataset = merge_datasets(
                datasets=[existing_dataset, *datasets],
                output_repo_id=repo_id,
                output_dir=staging_root,
                concatenate_data=concatenate_data,
                concatenate_videos=concatenate_videos,
            )
            shutil.rmtree(output_root)
            shutil.move(str(staging_root), str(output_root))
        merged_dataset = LeRobotDataset(repo_id=repo_id, root=output_root)
    else:
        merged_dataset = merge_datasets(
            datasets=datasets,
            output_repo_id=repo_id,
            output_dir=output_root,
            concatenate_data=concatenate_data,
            concatenate_videos=concatenate_videos,
        )
    return merged_dataset
