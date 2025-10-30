# Karam Daaboul | daaboul@fzi.de

"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from typing import Any, Dict
import gymnasium as gym
import numpy as np
import torch

from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.managers.action_manager import ActionManager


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
                    "names": names,}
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
            "shape": (action_mgr.total_action_dim, ),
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
    """Encode a frame based on the provided features schema.

    Args:
        features: Feature definitions from get_features_from_env()
        obs: Observation from environment step
        action: Action taken in environment

    Returns:
        Dictionary containing frame data formatted for LeRobot dataset
    """
    frame: Dict[str, Any] = {}

    # Normalize tensors to numpy and ensure proper dtype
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
                frame[full_key] = value[full_key.split('.')[-1]]
                continue

            # handle state observation that are concatenated
            frame[full_key] = value.reshape(shape)
    else:
        raise RuntimeError(f"Expected type of obs to be of type {dict} bur found {type(obs)}.")

    # Add action (already converted to float32 above)
    frame["action"] = action

    return frame


def extract_action_from_info(env, info: Dict[str, Any]) -> np.ndarray:
    """Extract the executed action from environment info.
    
    Args:
        info: Information dictionary from environment step
        
    Returns:
        Action array that was executed
    """
    # Try different possible action sources in info
    if 'teleop_action' in info and info['teleop_action'] is not None:
        action = info['teleop_action']
    elif 'keyboard_action' in info and info['keyboard_action'] is not None:
        action = info['keyboard_action']
    else:
        # If no teleoperation action was provided, use zeros
        action = np.zeros(env.action_space.shape)

    # Ensure proper format
    if not isinstance(action, np.ndarray):
        action = np.array(action, dtype=np.float32)

    return action
