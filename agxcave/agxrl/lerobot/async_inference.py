"""AGXCave adapters for LeRobot asynchronous inference."""

from __future__ import annotations

from queue import Queue
from typing import TYPE_CHECKING, Any

import torch
from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.helpers import (
    TimedAction,
    TimedObservation,
)
from lerobot.async_inference.robot_client import RobotClient
from lerobot.configs import PolicyFeature
from lerobot.utils.constants import OBS_IMAGES, OBS_STR

if TYPE_CHECKING:
    from .agxcave_robot import AgxCaveRobot

_EPISODE_INDEX_ATTR = "_agxcave_episode_index"


def _episode_index(value: Any) -> int:
    return int(getattr(value, _EPISODE_INDEX_ATTR, 0))


def _mark_episode(value: Any, episode_index: int) -> Any:
    setattr(value, _EPISODE_INDEX_ATTR, episode_index)
    return value


def _reset_server_policy_for_episode(server: Any, observation: Any) -> int:
    episode_index = _episode_index(observation)
    if getattr(server, _EPISODE_INDEX_ATTR, None) == episode_index:
        return episode_index

    server.policy.reset()
    with server._predicted_timesteps_lock:
        server._predicted_timesteps = {observation.get_timestep()}
    server.last_processed_obs = None
    server.fps_tracker.reset()
    setattr(server, _EPISODE_INDEX_ATTR, episode_index)
    server.logger.info("Reset policy for AGXCave episode %d.", episode_index)
    return episode_index


class AgxCaveRobotClient(RobotClient):
    """LeRobot client that keeps action chunks isolated between AGXCave episodes."""

    robot: AgxCaveRobot

    def __init__(self, config: RobotClientConfig, *, num_episodes: int | None = None) -> None:
        self.num_episodes = num_episodes
        super().__init__(config)

    def actions_available(self):
        if self.robot.viewer_has_closed():
            self.shutdown_event.set()
            return False
        return super().actions_available()

    def send_observation(self, obs) -> bool:
        _mark_episode(obs, self.robot.episode_index)
        return super().send_observation(obs)

    def _aggregate_action_queues(self, incoming_actions, aggregate_fn=None):
        episode_index = self.robot.episode_index
        episode_actions = [action for action in incoming_actions if _episode_index(action) == episode_index]
        dropped = len(incoming_actions) - len(episode_actions)
        if dropped:
            self.logger.debug(
                "Dropped %d stale action(s) from an earlier AGXCave episode.",
                dropped,
            )
        return super()._aggregate_action_queues(episode_actions, aggregate_fn)

    def _reset_for_next_episode(self) -> None:
        episode_index = self.robot.episode_index
        with self.action_queue_lock:
            self.action_queue = Queue()
        with self.latest_action_lock:
            self.latest_action = -1
        self.robot.reset(seed=self.robot.config.seed + episode_index)
        self.must_go.set()
        self.logger.info("Started AGXCave episode %d with a fresh action queue.", episode_index)

    def control_loop_action(self, verbose: bool = False) -> dict[str, Any]:
        performed_action = super().control_loop_action(verbose)
        if self.robot.last_terminated or self.robot.last_truncated:
            if self.num_episodes is not None and self.robot.episode_index >= self.num_episodes:
                self.shutdown_event.set()
            else:
                self._reset_for_next_episode()
        return performed_action


def prepare_raw_observation(
    robot_obs: dict[str, Any],
    lerobot_features: dict[str, dict],
    policy_image_features: dict[str, PolicyFeature],
) -> dict[str, torch.Tensor]:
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
    image_dict = {}
    for key in image_keys:
        shape = policy_image_features[key].shape
        if len(shape) != 3:
            raise ValueError(f"Expected a 3D image shape, got {shape}")
        resize_dims = (shape[0], shape[1], shape[2])
        image_dict[key] = resize_robot_observation_image(torch.tensor(lerobot_obs[key]), resize_dims)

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


def patch_lerobot_async_episode_lifecycle() -> None:
    """Reset server policy state and tag returned actions at AGXCave episode boundaries."""
    from lerobot.async_inference.policy_server import PolicyServer

    if getattr(PolicyServer._predict_action_chunk, "_agxcave_episode_patch", False):
        return

    original_predict_action_chunk = PolicyServer._predict_action_chunk

    def predict_action_chunk(
        self: PolicyServer,
        observation_t: TimedObservation,
    ) -> list[TimedAction]:
        episode_index = _reset_server_policy_for_episode(self, observation_t)
        actions = original_predict_action_chunk(self, observation_t)
        return [_mark_episode(action, episode_index) for action in actions]

    setattr(predict_action_chunk, "_agxcave_episode_patch", True)
    PolicyServer._predict_action_chunk = predict_action_chunk
