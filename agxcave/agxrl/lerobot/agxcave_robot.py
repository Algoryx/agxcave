from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import agx
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot

if TYPE_CHECKING:
    import gymnasium as gym

    from agxcave.agxenvs.assets.articulation import Articulation
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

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
        self.vc = None

        default_input_keys = [key for key in self.meta.features if key.startswith("observation.")]
        default_output_keys = [key for key in self.meta.features if key == "action" or key.startswith("action.")]
        valid_input_keys = _feature_names(config.input_features, default_input_keys)
        valid_output_keys = _feature_names(config.output_features, default_output_keys)

        self.features = self._select_features(valid_input_keys + valid_output_keys)
        self.action_names = self._select_action_names(valid_output_keys)

        self._env = None
        self._robot = None
        self._kinematic_chain = None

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

    def configure_video_capture(self) -> None:
        if not self.config.capture_eval_video or self._env is None:
            return
        app = self.env.unwrapped.app  # type: ignore
        app.setupVideoCaptureRenderTotexture()
        app.setAllowWindowResizing(False)
        self.vc = app.getVideoServerCapture()
        if self.config.captured_eval_video_path is not None:
            file_name = self.config.captured_eval_video_path
            if not file_name.endswith(".mp4"):
                file_name += ".mp4"
            self.vc.setFilename(file_name)
        self.vc.setEnableSyncWithSimulation(False)
        self.vc.startCapture()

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
    def env(self) -> gym.Env:
        if self._env is None:
            raise ValueError("AgxCaveRobot is not connected.")
        return self._env

    @property
    def robot(self) -> Articulation:
        if self._robot is None:
            robot = self.env.unwrapped.scene.get_asset(self.config.asset_name)
            if robot is None:
                raise ValueError(f"Asset {self.config.asset_name!r} was not found.")
            self._robot = robot
        return self._robot

    @property
    def kinematic_chain(self) -> KinematicChain:
        if self._kinematic_chain is None:
            self._kinematic_chain = self.robot.kinematic_chain
        return self._kinematic_chain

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
        self.configure_video_capture()
        self.obs, self.info = self.env.reset(seed=self.config.seed)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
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

        ee_pred = self.joint_space_to_ee(action_array)
        joint_pred = self.ee_to_joint_space(ee_pred, init_guess=action_array[:7])
        print("predicted ee: ", ee_pred)
        print("original: ", action_array)
        print("back: ", joint_pred)
        print("diff: ", action_array - np.array(joint_pred))

        self.obs, reward, terminated, truncated, self.info = self.env.step(action_array)

        if terminated or truncated:
            self._episode_index += 1
            logger.info("AGXCave episode %d ended; resetting env.", self._episode_index)
            self.reset(seed=self.config.seed + self._episode_index)

        self.last_reward = reward
        self.last_terminated = terminated
        self.last_truncated = truncated
        return action

    def disconnect(self) -> None:
        if self.vc is not None:
            self.vc.stopProcess()
            logger.info(f"Saved captured video to: {self.vc.getFilename()}")

        if self._env is not None:
            self._env.close()
        self._env = None
        self.obs = None
        self._is_connected = False

    def joint_space_to_ee(
        self,
        joint_action: Sequence[float],
        **kwargs,
    ) -> list[float]:
        action_values = list(joint_action)
        _term, start, end = self._chain_action_term()
        extra_action = action_values[:start] + action_values[end:]
        chain_action = action_values[start:end]

        rot, pos = self.kinematic_chain.compute_FK_b(chain_action)

        return [*pos, *rot, *extra_action]

    def ee_to_joint_space(
        self,
        ee_pose: Sequence[float],
        init_guess: Sequence[float] | None = None,
        **kwargs,
    ) -> list[float] | None:
        if len(ee_pose) < 7:
            raise ValueError(f"Expected ee_pose to start with [x, y, z, qx, qy, qz, qw], got {len(ee_pose)} values.")
        pass
        extra_action = list(ee_pose[7:])
        q_current = self._chain_q_from_init_guess(init_guess)

        q_solved = self.kinematic_chain.compute_IK_b(
            q_current=q_current,
            p_target=agx.Vec3(*ee_pose[:3]),
            rot_target=agx.Quat(*ee_pose[3:7]),
        )
        if q_solved is None:
            return None
        return [*q_solved, *extra_action]

    def _chain_q_from_init_guess(self, init_guess: Sequence[float] | None) -> list[float]:
        if init_guess is None:
            return self._current_chain_q()
        return list(init_guess)

    def _current_chain_q(self) -> list[float]:
        joint_names = self._chain_joint_names()
        missing = [name for name in joint_names if name not in self.robot.joint_interface.joints]
        if missing:
            raise RuntimeError(f"Kinematic chain joints not found in joint interface: {missing}.")
        return [
            self.robot.joint_interface.joints[name].affine.inv_map(self.robot.joint_interface.joints[name].position)
            for name in joint_names
        ]

    def _chain_joint_names(self) -> tuple[str, ...]:
        return tuple(
            joint.getName().removeprefix(f"{self.robot.cfg.model_name}.")
            for joint in self.kinematic_chain.controllable_joints
        )

    def _joint_interface_names(self) -> tuple[str, ...]:
        return tuple(joint.removeprefix(f"{self.robot.cfg.model_name}.") for joint in self.robot.joint_interface.joints)

    def _chain_action_term(self):
        if self._env is None:
            raise RuntimeError("AgxCaveRobot is not connected.")

        chain_joint_names = self._chain_joint_names()
        start = 0
        for term in self.env.unwrapped.action_manager._terms.values():
            end = start + term.action_dim
            if tuple(term.action_names or ()) == chain_joint_names:
                return term, start, end
            start = end

        raise RuntimeError(
            f"Could not find action term matching kinematic chain joints {chain_joint_names}. "
            f"Available action terms: {self.env.unwrapped.action_manager.active_terms}"
        )
