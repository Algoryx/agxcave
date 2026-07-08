"""AGXCave adapters for LeRobot asynchronous inference."""

from __future__ import annotations

from typing import Any

import torch
from lerobot.configs import PolicyFeature
from lerobot.utils.constants import OBS_IMAGES, OBS_STR


def prepare_raw_observation(
    robot_obs: dict[str, Any],
    lerobot_features: dict[str, dict],
    policy_image_features: dict[str, PolicyFeature],
) -> dict[str, Any]:
    """Matches keys from the raw robot_obs dict to the keys expected by a given policy (passed as
    policy_image_features)."""
    from lerobot.async_inference.helpers import (
        extract_images_from_raw_observation,
        is_image_key,
        make_lerobot_observation,
        resize_robot_observation_image,
    )

    # 1. {motor.pos1:value1, motor.pos2:value2, ..., laptop:np.ndarray} ->
    # -> {observation.state:[value1,value2,...], observation.images.laptop:np.ndarray}
    lerobot_obs = make_lerobot_observation(robot_obs, lerobot_features)
    # 2. Greps all observation.images.<> keys
    image_keys = list(filter(is_image_key, lerobot_obs))

    image_dict = {image_k: extract_images_from_raw_observation(lerobot_obs, image_k) for image_k in image_keys}

    # Turns the image features to (C, H, W) with H, W matching the policy image features.
    # This reduces the resolution of the images
    image_dict = {
        key: resize_robot_observation_image(torch.tensor(lerobot_obs[key]), policy_image_features[key].shape)  # type: ignore
        for key in image_keys
    }

    # PATCH: Instead of extracting only 'observation.state', extract all remaining observations
    non_image_dict = {}
    for key, value in lerobot_obs.items():
        if not key.startswith(OBS_STR) or key.startswith(OBS_IMAGES):
            continue

        obs_feature = torch.as_tensor(value)
        if obs_feature.ndim == 1:
            obs_feature = obs_feature.unsqueeze(0)
        non_image_dict[key] = obs_feature

    if "task" in robot_obs:
        non_image_dict["task"] = robot_obs["task"]

    return {**non_image_dict, **image_dict}


def patch_lerobot_async_observation_conversion() -> None:
    """Patch LeRobot's async server to keep all observation features, not only 'state' and 'images'."""
    from lerobot.async_inference import helpers

    helpers.prepare_raw_observation = prepare_raw_observation
