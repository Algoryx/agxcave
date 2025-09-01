# Karam Daaboul | daaboul@fzi.de

"""Dataset utilities for converting AGX Cave environment data to LeRobot format."""

from typing import Any, Dict
import gymnasium as gym
import numpy as np
import torch


def get_features_from_env(env) -> Dict[str, Dict[str, Any]]:
    """Extract feature definitions from the AGX Cave environment for LeRobot.

    Uses the gym spaces to infer shapes and types to avoid runtime heuristics.

    Args:
        env: AGX Cave environment with observation_space and action_space

    Returns:
        Dictionary of feature definitions compatible with LeRobot dataset format
    """
    features: Dict[str, Dict[str, Any]] = {}

    obs_space = env.observation_space
    action_space = env.action_space

    # Observation features
    if isinstance(obs_space, gym.spaces.Dict):
        for key, space in obs_space.spaces.items():
            is_image_like = (
                key.startswith("camera") or
                ("image" in key.lower()) or
                ("rgb" in key.lower())
            )
            if (is_image_like and isinstance(space, gym.spaces.Box) and
                    len(space.shape) == 3):
                h, w, c = space.shape
                features[f"observation.{key}"] = {
                    "dtype": "video",
                    "shape": (c, h, w),
                    "names": ["channel", "height", "width"],
                }
            elif isinstance(space, gym.spaces.Box):
                names = None
                if len(space.shape) == 1:
                    names = [f"{key}_{i}" for i in range(space.shape[0])]
                features[f"observation.{key}"] = {
                    "dtype": "float32",
                    "shape": space.shape,
                    "names": names,
                }
    elif isinstance(obs_space, gym.spaces.Box):
        names = None
        if len(obs_space.shape) == 1:
            names = [f"state_{i}" for i in range(obs_space.shape[0])]
        features["observation.state"] = {
            "dtype": "float32",
            "shape": obs_space.shape,
            "names": names,
        }

    # Action features
    if isinstance(action_space, gym.spaces.Box):
        names = None
        if len(action_space.shape) == 1:
            names = [f"action_{i}" for i in range(action_space.shape[0])]
        features["action"] = {
            "dtype": "float32",
            "shape": action_space.shape,
            "names": names,
        }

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
            src_key = full_key.split("observation.", 1)[1]
            if src_key not in obs:
                continue
            value = obs[src_key]
            if isinstance(value, torch.Tensor):
                value = value.numpy()

            dtype = meta.get("dtype")
            shape = meta.get("shape")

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