# Karam Daaboul | daaboul@fzi.de

"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from typing import Any, Dict
import gymnasium as gym
import numpy as np
import torch

from agxcave.agxenvs.managers.observation_manager import ObservationManager


def get_features_from_env(env) -> Dict[str, Dict[str, Any]]:
    """Extract feature definitions from the AGX Cave environment for LeRobot.

    Uses the ObservationManager to infer shapes and types to avoid runtime heuristics.

    Args:
        env: AGX Cave environment with observation_space and action_space

    Returns:
        Dictionary of feature definitions compatible with LeRobot dataset format
    """

    print(env)

    mgr: ObservationManager = env.unwrapped.observation_manager
    # TODO handle the same way as for observations
    action_space = env.action_space

    dataset_features: Dict[str, Dict[str, Any]] = {}

    # Observation features
    # go through keys of group names aand values are list of names of the terms
    # TODO handle rgbd, only depth, and case of not concatenaation
    for group, terms in mgr.active_terms.items():
        term_shapes = mgr.group_obs_term_dim[group]
        concat = mgr.group_obs_concatenate[group]

        # go through the names of the terms
        for term, shp in zip(terms, term_shapes):
            # handle the case of rgb image
            if len(shp) == 3:
                dataset_features[f"observation.{group}.{term}"] = {
                    "dtype": "video",
                    "shape": shp,
                    "names": ["channel", "height", "width"],
                }

        if concat:
            names = []
            for i, shape in enumerate(term_shapes):
                names.extend([f"{terms[i]}_{j}" for j in range(shape[-1])])
            dataset_features[f"observation.{group}"] = {
                    "dtype": "float32",
                    "shape": mgr.group_obs_dim[group],
                    "names": names,}

    # Action features
    if isinstance(action_space, gym.spaces.Box):
        names = None
        if len(action_space.shape) == 1:
            names = [f"action_{i}" for i in range(action_space.shape[0])]
        dataset_features["action"] = {
            "dtype": "float32",
            "shape": action_space.shape,
            "names": names,
        }

    return dataset_features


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

            dtype = meta.get("dtype")
            shape = meta.get("shape")

            if isinstance(value, dict):
                frame[full_key] = value[full_key.split('.')[-1]]
                continue

            if (dtype == "video" and isinstance(shape, (list, tuple)) and
                    len(shape) == 3):
                # Expect env images are HWC; convert to CHW
                if value.ndim == 3:
                    frame[full_key] = np.transpose(value, (2, 0, 1))
                else:
                    frame[full_key] = value
            elif dtype == "float32":
                # Ensure float32 dtype for state observations
                if value.ndim > 1 and value.shape[0] == 1:
                    processed_value = value.squeeze(0)
                else:
                    processed_value = value
                if hasattr(processed_value, 'astype'):
                    frame[full_key] = processed_value.astype(np.float32)
                else:
                    frame[full_key] = np.array(
                        processed_value, dtype=np.float32
                    )
            else:
                # Default: ensure 1D when needed
                if value.ndim > 1 and value.shape[0] == 1:
                    processed_value = value.squeeze(0)
                else:
                    processed_value = value
                if hasattr(processed_value, 'astype'):
                    frame[full_key] = processed_value.astype(np.float32)
                else:
                    frame[full_key] = np.array(
                        processed_value, dtype=np.float32
                    )
    else:
        # Single observation case
        value = obs
        if isinstance(value, torch.Tensor):
            value = value.numpy()
        # Map to the only observation feature key if present, else fallback
        obs_keys = [k for k in features.keys() if k.startswith("observation.")]
        target_key = obs_keys[0] if len(obs_keys) > 0 else "observation.state"
        if value.ndim > 1:
            processed_value = value.squeeze().flatten()
        else:
            processed_value = value.squeeze()
        if hasattr(processed_value, 'astype'):
            frame[target_key] = processed_value.astype(np.float32)
        else:
            frame[target_key] = np.array(processed_value, dtype=np.float32)

    # Add action (already converted to float32 above)
    frame["action"] = action

    return frame
