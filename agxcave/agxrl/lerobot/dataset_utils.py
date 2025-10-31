# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com


"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from typing import Any, Dict, Literal
import logging
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.managers.action_manager import ActionManager


logger = logging.getLogger(__name__)
WriteMode = Literal["append", "overwrite", "error"]


def get_features_from_env(env) -> Dict[str, Dict[str, Any]]:
    """Extract feature definitions from the AGX Cave environment for LeRobot.

    Uses the ObservationManager to infer shapes and types to avoid runtime heuristics.

    Args:
        env: AGX Cave environment with observation_space and action_space

    Returns:
        Dictionary of feature definitions compatible with LeRobot dataset format
    """

    obs_mgr: ObservationManager = env.unwrapped.observation_manager
    action_mgr: ActionManager = env.unwrapped.action_manager
    action_space = env.action_space

    features: Dict[str, Dict[str, Any]] = {}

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
        # TODO handle rgbd, depth, and other terms that shoudld not be contacted?
        else:
            # go through the names of the terms
            for term, shp in zip(terms, term_shapes):
                # handle the case of rgb image
                if len(shp) == 3:
                    features[f"observation.{group}.{term}"] = {
                        "dtype": "video",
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
        raise NotImplementedError(
            f"Only Box space supported, got type: {type(action_space).__name__}."
        )

    return features


def build_frame_from_features(
    features: Dict[str, Dict[str, Any]], obs: Any, action: Any
) -> Dict[str, Any]:
    """Build a lerobot frame based on the provided features schema.

    Args:
        features: Feature definitions from get_features_from_env()
        obs: Observation from environment step
        action: Action taken in environment

    Returns:
        Dictionary containing frame data formatted for LeRobot dataset
    """
    frame: Dict[str, Any] = {}

    if isinstance(action, torch.Tensor):
        action = action.numpy()

    # Ensure action is float32 as expected by LeRobot
    if isinstance(action, np.ndarray):
        action = action.astype(np.float32)
    elif isinstance(action, (list, tuple)):
        action = np.array(action, dtype=np.float32)
    else:
        action = np.array([action], dtype=np.float32)

    # Handle dict or single observation
    if isinstance(obs, dict):
        for full_key, meta in features.items():
            if not full_key.startswith("observation."):
                continue
            # Extract source key in env obs dict
            src_key = full_key.split(".")[1]
            if src_key not in obs:
                continue
            value = obs[src_key]
            if isinstance(value, torch.Tensor):
                value = value.numpy()

            shape = meta.get("shape")

            # this one will handle the images
            if isinstance(value, dict):
                frame[full_key] = value[full_key.split(".")[-1]]
                continue

            # handle state observation that are concatenated
            frame[full_key] = value.reshape(shape)
    else:
        raise RuntimeError(f"Expected type of obs to be of type {dict} bur found {type(obs)}.")

    frame["action"] = action

    return frame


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
            out.mkdir(parents=True, exist_ok=True)
        elif on_exist == "append":
            logger.info("Appending to existing dataset directory: %s", out)
            # no touching existing files
        else:  # 'error'
            raise FileExistsError(
                f"Dataset directory exists: {out}. "
                + "Use --on-exist append/overwrite or change --dataset_id."
            )
    else:
        # out.mkdir(parents=True, exist_ok=True)
        logger.info("Dataset directory will be created at first write: %s", out)
    return out


def create_or_open_dataset(
    *,
    repo_id: str,
    fps: int,
    features: Dict[str, Any],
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
    - append on existing -> open existing via constructor
    - append on missing -> create()
    """
    logger.info(
        "Preparing LeRobot dataset: repo_id=%s, root=%s (mode=%s)", repo_id, output_root, on_exist
    )

    exists = output_root.exists()
    if on_exist == "append" and exists:
        # open existing dataset for appending
        ds = LeRobotDataset(repo_id=repo_id, root=str(output_root))
        # sanity-check
        if ds.meta.features != features:
            raise ValueError("Feature schema mismatch when appending.")
        return ds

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
