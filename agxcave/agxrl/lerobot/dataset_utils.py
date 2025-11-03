# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com


"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from typing import Any, Dict, Literal
import logging
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import OBS_STR, ACTION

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


def prepare_obs_for_lerobot(obs: dict, features: dict) -> dict:
    lerobot_obs = {}
    for obs_key, obs_val in obs.items():

        # make sure the observation exists among the observation features
        for feat_key in features.keys():
            if feat_key.startswith(OBS_STR) and obs_key in feat_key:
                break
        else:
            continue

        # non concatenated terms
        if isinstance(obs_val, dict):
            for kk, vv in obs_val.items():
                # For images, LeRobot expects top-level keys like "rgb".
                # It also assumes we have HWC and not CHW
                lerobot_obs[kk] = vv.permute(1, 2, 0).contiguous().numpy()
        else:
            lerobot_key = f"observation.{obs_key}"
            feature_dict = features[lerobot_key]
            for i, name in enumerate(feature_dict['names']):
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
