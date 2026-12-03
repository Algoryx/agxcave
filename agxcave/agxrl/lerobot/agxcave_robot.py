from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from lerobot.configs import PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env
from agxcave.agxrl.lerobot.environment import create_env

if TYPE_CHECKING:
    import gymnasium as gym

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
    dataset_id: str | None = None
    policy_features: dict[str, PolicyFeature] | None = None
    dataset_root: str = "datasets"
    seed: int = 0
    max_steps: int | None = None
    agx_args: list[str] | None = None
    input_features: list[str] | None = None
    output_features: list[str] | None = None
    capture_eval_video: bool = False
    captured_eval_video_path: str | None = None
    headless: bool = False
    render_interval: int = 1
    apply_play_mode: bool = False
    """Apply the task playback profile; leave false for dataset replay."""


class AgxCaveRobot(Robot):
    config_class = AgxCaveRobotConfig
    name = "agxcave_robot"

    def __init__(self, config: AgxCaveRobotConfig) -> None:
        super().__init__(config)
        self.config = config
        self.meta = (
            LeRobotDatasetMetadata(
                repo_id=config.dataset_id,
                root=str(Path(config.dataset_root) / Path(config.dataset_id)),
            )
            if config.dataset_id is not None
            else None
        )
        self.obs: dict[str, Any] | None = None
        self.info: dict[str, Any] = {}
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._is_connected = False
        self._episode_index = 0
        self._video_capture = None

        self.features: dict[str, dict] = {}
        self.action_names: list[str] = []
        if self.meta is not None:
            self._configure_features(self.meta.features)
        elif config.policy_features is None:
            raise ValueError("Provide dataset_id or checkpoint policy_features.")

        self._env = None

    def _configure_features(self, available_features: dict[str, dict]) -> None:
        default_inputs = [key for key in available_features if key.startswith("observation.")]
        default_outputs = [key for key in available_features if key == "action" or key.startswith("action.")]
        inputs = _feature_names(self.config.input_features, default_inputs)
        outputs = _feature_names(self.config.output_features, default_outputs)
        keys = inputs + outputs
        unknown = [key for key in keys if key not in available_features]
        if unknown:
            raise ValueError(f"Unknown LeRobot feature(s): {unknown}")
        if self.config.policy_features is not None:
            for key, feature in self.config.policy_features.items():
                if key not in available_features or tuple(feature.shape) != tuple(available_features[key]["shape"]):
                    raise ValueError(f"Checkpoint feature {key!r} is incompatible with the task environment.")
        self.features = {key: available_features[key] for key in keys}
        self.action_names = [name for key in outputs for name in self.features[key]["names"]]

    def _configure_video_capture(self) -> None:
        if not self.config.capture_eval_video or self._env is None:
            return
        app = cast(ManagerBasedEnv, self.env.unwrapped).app
        if app is None:
            raise RuntimeError(
                "Cannot capture evaluation video because no AGX OSG application is available. "
                "Enable rendering or set capture_eval_video=False."
            )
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
        """Describe flat scalar components and HWC cameras using qualified observation keys."""
        features = {}

        # Add features
        for key, feature in self.features.items():
            if not key.startswith("observation."):
                continue
            if feature["dtype"] not in {"image", "video"}:
                features.update(dict.fromkeys((f"{key}.{name}" for name in feature["names"]), float))
                continue
            shape = feature["shape"]
            if len(shape) != 3:
                raise ValueError(f"Expected image feature {key} to have 3 dimensions, got {shape}")
            channels, height, width = shape
            features[key] = (height, width, channels)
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
    def control_dt(self) -> float:
        return cast(ManagerBasedEnv, self.env.unwrapped).step_dt

    def connect(self, calibrate: bool = True) -> None:
        """Start AgxCave task in simulation."""
        self._env = create_env(
            self.config.task,
            "policy",
            keep_only_max_steps=True,
            max_steps=self.config.max_steps,
            agx_args=self.config.agx_args,
            headless=self.config.headless,
            render_interval=self.config.render_interval,
            apply_play_mode=self.config.apply_play_mode,
        )
        try:
            if self.config.policy_features is not None:
                self._configure_features(get_features_from_env(self.env))
            self._configure_video_capture()
            self.obs, self.info = self.env.reset(seed=self.config.seed)
        except Exception:
            self.disconnect()
            raise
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
        """Return flat sensory values with HWC uint8 cameras, without merging vector groups."""
        if not self._is_connected or self._env is None:
            raise RuntimeError("AGXCave robot is not connected.")
        if self.obs is None:
            raise RuntimeError("Missing observation")

        result = {}
        for name, feature in self.features.items():
            if not name.startswith("observation."):
                continue
            path = name.removeprefix("observation.")
            if feature["dtype"] in {"image", "video"}:
                group, term = path.split(".", 1)
                image = self.obs[group][term][0].permute(1, 2, 0).contiguous().cpu().numpy()
                if np.issubdtype(image.dtype, np.floating):
                    # camera_rgb returns normalized [0, 1]; LeRobot cameras use byte pixels.
                    image = np.rint(image * 255).clip(0, 255).astype(np.uint8)
                result[name] = image
            else:
                values = self.obs[path][0].detach().cpu().numpy()
                for component, value in zip(feature["names"], values, strict=True):
                    result[f"{name}.{component}"] = float(value)
        return result

    def hold(self) -> None:
        """Freeze simulation: physics advances only through send_action()."""

    def render_wait(self) -> None:
        """Keep viewer events responsive without taking an environment step."""
        cast(ManagerBasedEnv, self.env.unwrapped)._sim_ctx.render()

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

    def viewer_has_closed(self) -> bool:
        app = cast(ManagerBasedEnv, self.env.unwrapped).app
        return app is not None and app.done()

    def disconnect(self) -> None:
        if self._video_capture is not None:
            self._video_capture.stopProcess()
            logger.info(f"Saved captured video to: {self._video_capture.getFilename()}")

        if self._env is not None:
            self._env.close()
        self._env = None
        self.obs = None
        self._is_connected = False
