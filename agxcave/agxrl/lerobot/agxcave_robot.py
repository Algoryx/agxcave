from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from agxcave.agxenvs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
)
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxrl.lerobot.convert_spaces import (
    FromJointSpaceConverter,
    FromTaskSpaceConverter,
    MissingActionCfgError,
)
from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot

if TYPE_CHECKING:
    import gymnasium as gym

    from agxcave.agxenvs.assets.articulation import Articulation

logger = logging.getLogger(__name__)


def _feature_names(configured: list[str] | str | None, default: list[str]) -> list[str]:
    if configured is None:
        return default
    if isinstance(configured, str):
        return configured.split()
    return list(configured)


@RobotConfig.register_subclass("agxcave_robot")
@dataclass(kw_only=True)
class AgxCaveRobotConfig(RobotConfig):
    task: str
    dataset_id: str
    dataset_root: str = "datasets"
    asset_name: str = "robot"
    seed: int = 0
    max_steps: int | None = None
    agx_args: list[str] | None = None
    input_features: list[str] | None = None
    output_features: list[str] | None = None
    capture_eval_video: bool = False
    captured_eval_video_path: str | None = None
    headless: bool = False
    converted_action_scale: Sequence[float] | float = 1.0
    converted_action_offset: Sequence[float] | float = 0.0
    action_term_to_convert: str = "arm_action"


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
        self.obs: dict[str, Any] | None = None
        self.info: dict[str, Any] = {}
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._is_connected = False
        self._episode_index = 0
        self._video_capture = None

        default_input_keys = [key for key in self.meta.features if key.startswith("observation.")]
        default_output_keys = [key for key in self.meta.features if key == "action" or key.startswith("action.")]
        valid_input_keys = _feature_names(config.input_features, default_input_keys)
        valid_output_keys = _feature_names(config.output_features, default_output_keys)

        self.features = self._select_features(valid_input_keys + valid_output_keys)
        self.action_names = self._select_action_names(valid_output_keys)

        self._env = None
        self._robot = None
        self._actions_are_in_ee_space = None
        self._from_task_space_processor = None
        self._from_joint_space_processor = None
        self._action_space_converter = None

    def _select_features(self, feature_keys: list[str]) -> dict[str, dict]:
        unknown = [key for key in feature_keys if key not in self.meta.features]
        if unknown:
            raise ValueError(f"Unknown LeRobot feature(s): {unknown}")
        return {key: self.meta.features[key] for key in feature_keys}

    def _select_action_names(self, valid_output_keys) -> list[str]:
        names = []
        for key in valid_output_keys:
            names.extend(self.meta.features[key]["names"])
        return names

    def _configure_video_capture(self) -> None:
        if not self.config.capture_eval_video or self._env is None:
            return
        app = self.env.unwrapped.app  # type: ignore
        app.setupVideoCaptureRenderTotexture()
        app.setAllowWindowResizing(False)
        self._video_capture = app.getVideoServerCapture()
        if self.config.captured_eval_video_path is not None:
            file_name = self.config.captured_eval_video_path
            if not file_name.endswith(".mp4"):
                file_name += ".mp4"
            self._video_capture.setFilename(file_name)
        self._video_capture.setEnableSyncWithSimulation(False)
        self._video_capture.startCapture()

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        features = {}

        # Add features
        for key, feature in self.features.items():
            if not key.startswith("observation."):
                continue
            if not key.startswith("observation.images."):
                features.update(dict.fromkeys(feature["names"], float))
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
        return dict.fromkeys(self.action_names, float)

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def episode_index(self) -> int:
        return self._episode_index

    @property
    def env(self) -> gym.Env:
        if self._env is None:
            raise ValueError("AgxCaveRobot is not connected.")
        return self._env

    @property
    def robot(self) -> Articulation:
        if self._robot is None:
            robot = self.env.unwrapped.scene.get_asset(self.config.asset_name)  # type: ignore
            if robot is None:
                raise ValueError(f"Asset {self.config.asset_name!r} was not found.")
            self._robot = robot
        return self._robot

    @property
    def actions_are_in_ee_space(self) -> bool:
        if self._actions_are_in_ee_space is None:
            terms = self.env.unwrapped.action_manager.active_terms  # type: ignore
            self._actions_are_in_ee_space = any(isinstance(term, TaskSpaceAction) for term in terms)
        return self._actions_are_in_ee_space

    @property
    def from_joint_space_processor(self) -> FromJointSpaceConverter | None:
        if self._from_joint_space_processor is None:
            from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

            cfg = parse_env_cfg(self.config.task, device="cpu", headless=True)
            action_term_cfg = getattr(cfg.actions, self.config.action_term_to_convert, None)
            if not isinstance(action_term_cfg, JointPositionActionCfg):
                raise MissingActionCfgError(
                    expected=(JointPositionActionCfg,),
                    actual=action_term_cfg,
                    action_term=self.config.action_term_to_convert,
                )
            self._from_joint_space_processor = FromJointSpaceConverter(
                cfg=action_term_cfg,
                env=self.env.unwrapped,  # type: ignore
                converted_action_offset=self.config.converted_action_offset,
                converted_action_scale=self.config.converted_action_scale,
            )
        return self._from_joint_space_processor

    @property
    def from_task_space_processor(self) -> FromTaskSpaceConverter | None:
        if self._from_task_space_processor is None:
            from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

            cfg = parse_env_cfg(self.config.task, device="cpu", headless=True)
            action_term_cfg = getattr(cfg.actions, self.config.action_term_to_convert, None)
            supported_cfgs = (TaskSpacePoseActionCfg, TaskSpacePositionActionCfg)
            if not isinstance(action_term_cfg, supported_cfgs):
                raise MissingActionCfgError(
                    expected=supported_cfgs,
                    actual=action_term_cfg,
                    action_term=self.config.action_term_to_convert,
                )
            self._from_task_space_processor = FromTaskSpaceConverter(
                cfg=action_term_cfg,
                env=self.env.unwrapped,  # type: ignore
                converted_action_offset=self.config.converted_action_offset,
                converted_action_scale=self.config.converted_action_scale,
            )
        return self._from_task_space_processor

    @property
    def action_space_converter(self) -> FromTaskSpaceConverter | FromJointSpaceConverter:
        if self._action_space_converter is None:
            conversion_error = None
            try:
                converter = self.from_task_space_processor
            except MissingActionCfgError as exc:
                conversion_error = exc
                converter = None
            if converter is None:
                try:
                    converter = self.from_joint_space_processor
                except MissingActionCfgError as exc:
                    conversion_error = exc
                    converter = None
            if converter is None:
                assert conversion_error is not None
                raise RuntimeError(
                    f"Action term {self.config.action_term_to_convert!r} has unsupported config type "
                    f"{conversion_error.actual_name}; supported types are JointPositionActionCfg, "
                    "TaskSpacePositionActionCfg, and TaskSpacePoseActionCfg."
                ) from conversion_error
            self._action_space_converter = converter
        return self._action_space_converter

    def connect(self, calibrate: bool = True) -> None:
        """Start AgxCave task in simulation."""
        import agxcave.agxtasks  # noqa: F401 - register tasks
        from agxcave.agxrl.lerobot.dataset_utils import create_env

        self._env = create_env(
            self.config.task,
            "policy",
            keep_only_max_steps=True,
            max_steps=self.config.max_steps,
            agx_args=self.config.agx_args,
            headless=self.config.headless,
        )
        self._configure_video_capture()
        self.obs, self.info = self.env.reset(seed=self.config.seed)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._episode_index = 0
        self._is_connected = True
        logger.info("Connected AGXCave robot env: %s", self.config.task)

    def reset(self, seed: int | None = None) -> None:
        if not self._is_connected or self._env is None:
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
        if not self._is_connected or self._env is None:
            raise RuntimeError("AGXCave robot is not connected.")
        if self.obs is None:
            raise RuntimeError("Missing observation")

        lerobot_obs = prepare_obs_for_lerobot(self.obs, self.features)
        return lerobot_obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._is_connected or self._env is None:
            raise RuntimeError("AGXCave robot is not connected.")

        action_names = self.action_names
        action_array = np.array([action[name] for name in action_names], dtype=np.float32)

        self.obs, reward, terminated, truncated, self.info = self.env.step(action_array)

        if terminated or truncated:
            self._episode_index += 1
            logger.info("AGXCave episode %d ended.", self._episode_index)

        self.last_reward = reward
        self.last_terminated = terminated
        self.last_truncated = truncated
        return action

    def disconnect(self) -> None:
        if self._video_capture is not None:
            self._video_capture.stopProcess()
            logger.info(f"Saved captured video to: {self._video_capture.getFilename()}")

        if self._env is not None:
            self._env.close()
        self._env = None
        self.obs = None
        self._is_connected = False

    def convert_action_space(self, action, init_guess=None, init_guess_type=None, **kwargs):
        return self.action_space_converter.transform_action_space(
            action, init_guess=init_guess, init_guess_type=init_guess_type
        )

    def absolute_to_relative_action(self, action, state, init_guess_type="joint_pos", **kwargs):
        return self.action_space_converter.absolute_to_relative_action(
            action, state=state, init_guess_type=init_guess_type
        )

    def relative_to_absolute_action(self, action, state, init_guess_type="joint_pos", **kwargs):
        return self.action_space_converter.relative_to_absolute_action(
            action, state=state, init_guess_type=init_guess_type
        )
