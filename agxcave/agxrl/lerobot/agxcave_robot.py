from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot


logger = logging.getLogger(__name__)


@RobotConfig.register_subclass("agxcave_robot")
@dataclass(kw_only=True)
class AgxCaveRobotConfig(RobotConfig):
    task: str
    dataset_id: str
    dataset_root: str = "datasets"
    seed: int = 0
    num_episodes: int | None = None
    max_steps: int | None = None
    auto_reset: bool = True
    agx_args: list[str] | None = None


class AgxCaveRobot(Robot):
    config_class = AgxCaveRobotConfig
    name = "agxcave_robot"

    def __init__(self, config: AgxCaveRobotConfig) -> None:
        super().__init__(config)
        self.config = config
        self.meta = LeRobotDatasetMetadata(
            repo_id=config.dataset_id,
            root=str(Path(config.dataset_root) / Path(config.dataset_id)),
        )
        self.env = None
        self.obs: dict[str, Any] | None = None
        self.info: dict[str, Any] = {}
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._is_connected = False
        self._episode_index = 0

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        features: dict[str, type | tuple[int, int, int]] = {}
        state_feature = self.meta.features.get("observation.state")
        if state_feature is not None:
            features.update({name: float for name in state_feature["names"]})

        for key, feature in self.meta.features.items():
            if not key.startswith("observation.images."):
                continue
            camera_name = key.removeprefix("observation.images.")
            shape = feature["shape"]
            if len(shape) != 3:
                raise ValueError(f"Expected image feature {key} to have 3 dimensions, got {shape}")
            channels, height, width = shape
            features[camera_name] = (height, width, channels)
        return features

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self.meta.features["action"]["names"], float)

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self._is_connected:
            return
        import agxcave.agxtasks  # noqa: F401 - register tasks
        from agxcave.agxrl.lerobot.dataset_utils import create_env

        self.env = create_env(
            self.config.task,
            "policy",
            keep_only_max_steps=True,
            max_steps=self.config.max_steps,
            agx_args=self.config.agx_args,
        )
        self.obs, self.info = self.env.reset(seed=self.config.seed)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._is_connected = True
        logger.info("Connected AGXCave robot env: %s", self.config.task)

    def reset(self, seed: int | None = None) -> None:
        if not self._is_connected or self.env is None:
            raise RuntimeError("AGXCave robot is not connected.")

        self.obs, self.info = self.env.reset(seed=seed)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def get_observation(self) -> dict[str, Any]:
        if not self._is_connected or self.obs is None:
            raise RuntimeError("AGXCave robot is not connected.")

        from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot

        raw_obs = prepare_obs_for_lerobot(self.obs, self.meta.features)
        return raw_obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._is_connected or self.env is None:
            raise RuntimeError("AGXCave robot is not connected.")

        action_names = self.meta.features["action"]["names"]
        action_array = np.array([action[name] for name in action_names], dtype=np.float32)

        try:
            self.obs, reward, terminated, truncated, self.info = self.env.step(action_array)
        except BaseException:
            logger.info("Closing AGXCave robot env after interrupted step.")
            self.disconnect()
            raise

        self.last_reward = float(reward)
        self.last_terminated = bool(terminated)
        self.last_truncated = bool(truncated)

        if terminated or truncated:
            self._episode_index += 1
            if self.config.num_episodes is not None and self._episode_index >= self.config.num_episodes:
                logger.info("AGXCave completed %d episode(s); stopping client.", self._episode_index)
                self.disconnect()
                raise KeyboardInterrupt

            if self.config.auto_reset:
                logger.info("AGXCave episode %d ended; resetting env.", self._episode_index)
                self.reset(seed=self.config.seed + self._episode_index)

        return action

    def disconnect(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env = None
        self.obs = None
        self._is_connected = False
