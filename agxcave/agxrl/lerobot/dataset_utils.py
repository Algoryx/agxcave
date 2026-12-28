"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import gymnasium as gym
import numpy as np
from lerobot.configs import DEPTH_MILLIMETER_UNIT, is_depth_map
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.depth_utils import MM_PER_METRE
from lerobot.datasets.feature_utils import features_equal_for_merge
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.utils.constants import ACTION, DEFAULT_FEATURES, OBS_STR

if TYPE_CHECKING:
    import torch

    from agxcave.agxenvs.managers.action_manager import ActionManager
    from agxcave.agxenvs.managers.observation_manager import ObservationManager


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

    Uses the observation and action managers to derive feature shapes and names.

    Args:
        env: AGX Cave environment with observation_space and action_space
        image_type: LeRobot storage type for RGB observations. Depth uses float32 images in millimeters.
        include_action_acceptance_annotation: Add the optional controller-acceptance annotation.

    Returns:
        Dictionary of feature definitions compatible with LeRobot dataset format
    """

    obs_mgr: ObservationManager = env.unwrapped.observation_manager
    action_mgr: ActionManager = env.unwrapped.action_manager
    action_space = env.action_space

    features = _observation_features(obs_mgr, image_type)
    features[ACTION] = _action_feature(action_mgr, action_space)

    if include_action_acceptance_annotation:
        features[ACTION_ACCEPTANCE_ANNOTATION] = {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        }

    return features


def _observation_features(
    obs_mgr: ObservationManager, image_type: Literal["image", "video"]
) -> dict[str, dict[str, Any]]:
    features: dict[str, dict[str, Any]] = {}
    for group, terms in obs_mgr.active_terms.items():
        concatenate = obs_mgr.group_obs_concatenate[group]
        has_history = any(steps > 1 for steps in obs_mgr.group_obs_history_length[group].values())
        if has_history and (not concatenate or len(obs_mgr.group_obs_dim[group]) != 1):
            raise NotImplementedError(
                f"LeRobot dataset features require flattened, concatenated observation history in group '{group}'. "
                "Stacked history and historical image/dictionary encoding are not supported."
            )

        if concatenate:
            features[f"observation.{group}"] = _vector_feature(obs_mgr, group, terms)
        else:
            features.update(_image_features(obs_mgr, group, terms, image_type))

    return features


def _vector_feature(obs_mgr: ObservationManager, group: str, terms: list[str]) -> dict[str, Any]:
    names = []
    for term, shape in zip(terms, obs_mgr.group_obs_term_dim[group]):
        names.extend(f"{term}_{index}" for index in range(shape[-1]))
    return {"dtype": "float32", "shape": obs_mgr.group_obs_dim[group], "names": names}


def _image_features(
    obs_mgr: ObservationManager, group: str, terms: list[str], image_type: Literal["image", "video"]
) -> dict[str, dict[str, Any]]:
    features: dict[str, dict[str, Any]] = {}
    term_shapes = obs_mgr.group_obs_term_dim[group]
    unsupported = [term for term, shape in zip(terms, term_shapes) if len(shape) != 4]
    if unsupported:
        raise ValueError(
            f"LeRobot collection does not support non-image terms in non-concatenated observation "
            f"group {group!r}: {', '.join(unsupported)}. Use concatenated vector groups and separate "
            "image groups."
        )
    for term, shape in zip(terms, term_shapes):
        channels = shape[1]
        feature = _base_image_feature(shape, image_type)
        if channels == 1:
            feature = _with_depth_metadata(feature)
        elif channels != 3:
            raise ValueError(
                f"Image term 'observation.{group}.{term}' has {channels} channels. "
                "LeRobot collection expects 1 channel for depth or 3 for RGB."
            )
        features[f"observation.{group}.{term}"] = feature

    return features


def _base_image_feature(shape: tuple[int, ...], image_type: Literal["image", "video"]) -> dict[str, Any]:
    return {
        "dtype": image_type,
        "shape": shape[1:],
        "names": ["channel", "height", "width"],
    }


def _with_depth_metadata(feature: dict[str, Any]) -> dict[str, Any]:
    return {**feature, "dtype": "image", "info": {"is_depth_map": True, "depth_unit": DEPTH_MILLIMETER_UNIT}}


def _action_feature(action_mgr: ActionManager, action_space: gym.Space) -> dict[str, Any]:
    if not isinstance(action_space, gym.spaces.Box):
        raise NotImplementedError(f"Only Box space supported, got type: {type(action_space).__name__}.")

    expanded_names = []
    for term_name, dim in zip(action_mgr.active_terms, action_mgr.action_term_dim):
        if dim == 1:
            expanded_names.append(term_name)
        else:
            expanded_names.extend(f"{term_name}_{idx}" for idx in range(dim))
    return {"dtype": "float32", "shape": (action_mgr.total_action_dim,), "names": expanded_names}


def prepare_obs_for_lerobot(obs: dict, features: dict) -> dict:
    """Prepare selected observations for LeRobot's frame builder."""
    lerobot_obs = {}
    for obs_key, obs_val in obs.items():
        lerobot_key = f"{OBS_STR}.{obs_key}"
        if isinstance(obs_val, dict):
            # build_dataset_frame strips the observation.images. prefix when looking up camera values.
            for term_name, image in obs_val.items():
                feature = features.get(f"{lerobot_key}.{term_name}")
                if feature is not None:
                    lerobot_obs[term_name] = _prepare_image(image, feature)
        elif lerobot_key in features:
            feature_dict = features[lerobot_key]
            for i, name in enumerate(feature_dict["names"]):
                lerobot_obs[name] = obs_val[0, i].numpy()
    return lerobot_obs


def _prepare_image(image: torch.Tensor, feature: dict) -> np.ndarray:
    """Convert a single batched CHW image to HWC, with float32 depth in the requested unit."""
    pixels = image[0].permute(1, 2, 0).contiguous()
    if is_depth_map(feature):
        # LeRobot divides uint8 image values by 255 during inference.
        pixels = pixels.float()
        if feature["info"]["depth_unit"] == DEPTH_MILLIMETER_UNIT:
            pixels = pixels * MM_PER_METRE
    return pixels.numpy()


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
    out = root / Path(repo_id)
    if out.exists():
        if on_exist == "overwrite":
            logger.warning("Overwriting existing dataset directory: %s", out)
            shutil.rmtree(out)
        elif on_exist == "append":
            logger.info("Appending to existing dataset directory: %s", out)
        else:
            raise FileExistsError(
                f"Dataset directory exists: {out}. " + "Use --on-exist append/overwrite or change --dataset-id."
            )
    else:
        logger.info("Dataset directory will be created at first write: %s", out)
    return out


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
        return LeRobotDataset.resume(repo_id=repo_id, root=str(output_root))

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
