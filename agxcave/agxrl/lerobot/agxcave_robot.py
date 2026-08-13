from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import agx
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.utils import agx_math
from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot

if TYPE_CHECKING:
    import gymnasium as gym

    from agxcave.agxenvs.assets.articulation import Articulation
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain
    from agxcave.agxenvs.control.joint import Joint

logger = logging.getLogger(__name__)
InitGuessSpace = Literal["action", "joint_pos", "rel_init_joint_pos", None]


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
    ik_position_tolerance: float = 1e-3
    ik_rotation_tolerance: float = 1e-3
    ik_max_joint_delta: float | None = 3.141592653589793
    ik_joint_limit_tolerance: float = 1e-4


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
        self._chain_joints = None
        self._chain_joint_names = None
        self._joint_interface_name_by_agx_joint_name = None
        self._actions_are_in_ee_space = None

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
            kinematic_chains = self.robot.kinematic_chains
            if len(kinematic_chains) > 1:
                raise NotImplementedError(
                    "Support for more than one kinematic chain per robot is not yet implemented for AgxCaveRobot."
                )
            self._kinematic_chain = tuple(kinematic_chains.values())[0]
        return self._kinematic_chain

    @property
    def chain_joint_names(self) -> tuple[str]:
        if self._chain_joint_names is None:
            self._chain_joint_names = tuple(
                joint.getName().removeprefix(f"{self.robot.cfg.model_name}.")
                for joint in self.kinematic_chain.controllable_joints
            )
        return self._chain_joint_names

    @property
    def chain_joints(self) -> list[Joint]:
        if self._chain_joints is None:
            chain_joint_names = self.chain_joint_names
            interface_joint_names = tuple(
                self.joint_interface_name_by_agx_joint_name.get(name, name) for name in chain_joint_names
            )
            missing = [name for name in interface_joint_names if name not in self.robot.joint_interface.joints]
            if missing:
                raise RuntimeError(f"Kinematic chain joints not found in joint interface: {missing}.")
            self._chain_joints = [self.robot.joint_interface.joints[name] for name in interface_joint_names]
        return self._chain_joints

    @property
    def joint_interface_name_by_agx_joint_name(self) -> dict[str, str]:
        if self._joint_interface_name_by_agx_joint_name is None:
            self._joint_interface_name_by_agx_joint_name = {
                joint.constraints.main.getName().removeprefix(f"{self.robot.cfg.model_name}."): ji_name
                for ji_name, joint in self.robot.joint_interface.joints.items()
            }
        return self._joint_interface_name_by_agx_joint_name

    @property
    def actions_are_in_ee_space(self) -> bool:
        if self._actions_are_in_ee_space is None:
            terms = self.env.unwrapped.action_manager.active_terms  # type: ignore
            self._actions_are_in_ee_space = any(isinstance(term, TaskSpaceAction) for term in terms)
        return self._actions_are_in_ee_space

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
        q: Sequence[float],
        **_kwargs,
    ) -> list[float]:
        """Compute the end-effector pose from joint positions in joint-interface space.

        The input joint positions follow the articulation's public
        ``joint_interface`` convention. The returned pose is expressed in the
        kinematic-chain base frame as ``[x, y, z, rx, ry, rz]``.
        """
        chain_dof = len(self.chain_joints)
        chain_q = q[:chain_dof]
        extra_action = list(q[chain_dof:])
        agx_q = self._inv_affine_map(chain_q)
        agx_quat, agx_pos = self.kinematic_chain.compute_FK_b(agx_q)
        angle, axis = agx_math.angle_axis_from(agx_quat)
        rot_vec = axis * angle
        return [*agx_pos, *rot_vec, *extra_action]

    def joint_space_to_ee_action(
        self,
        joint_action: Sequence[float],
        *_args,
        converted_action_scale: float = 1.0,
        **_kwargs,
    ) -> list[float]:
        """Convert a joint-space action into an end-effector action.

        The input uses the environment's raw joint-action space. Joint-action
        scaling and offsets are applied before forward kinematics. The resulting
        pose is converted to the requested end-effector action space, while
        non-chain action values are passed through unchanged.
        """
        # Transform from action space to control space
        action_values = list(joint_action)
        term, start, end = self._chain_action_term()

        extra_action = action_values[:start] + action_values[end:]
        joint_action_targets = action_values[start:end]
        joint_control_targets = self._apply_action_term_transform(term, joint_action_targets)

        # Perform FK
        ee_control_pose = self.joint_space_to_ee(joint_control_targets)

        # Transform from control space to new action space
        ee_action_pose = self._invert_new_action_term_transform(
            ee_control_pose,
            scale=converted_action_scale,
        )

        return [*ee_action_pose, *extra_action]

    def ee_to_joint_space(
        self,
        ee_pose: Sequence[float],
        init_guess: Sequence[float] | None = None,
        init_guess_space: InitGuessSpace = "joint_pos",
        **kwargs,
    ) -> list[float] | None:
        """Compute joint-interface positions corresponding to an end-effector pose.

        The input pose is expressed in the kinematic-chain base frame as
        ``[x, y, z, rx, ry, rz]``, where ``[rx, ry, rz]`` is an axis-angle rotation vector.
        The returned joint positions use the articulation's joint-interface convention.
        Any values after the pose are passed through unchanged.

        Returns ``None`` if inverse kinematics fails.

        If init_guess_space is longer than the klinematic chain, only the N first values are used.
        """
        if len(ee_pose) < 6:
            raise ValueError(f"Expected ee_pose to start with [x, y, z, rx, ry, rz], got {len(ee_pose)} values.")
        extra_action = list(ee_pose[6:])

        # Resolve init_guess
        init_guess = self._chain_q_from_init_guess(init_guess, init_guess_space, **kwargs)

        # Perform IK
        quat_rot = agx_math.quat_from_angle_axis(agx.Vec3(*ee_pose[3:6]))
        q_solved = self.kinematic_chain.compute_IK_b(
            q_current=init_guess,
            p_target=agx.Vec3(*ee_pose[:3]),
            rot_target=quat_rot,
        )
        if q_solved is None or not self._is_valid_ik_solution(
            q_solved,
            init_guess,
            p_target=agx.Vec3(*ee_pose[:3]),
            rot_target=quat_rot,
        ):
            return None
        control_chain_action = self._apply_affine_map(q_solved)

        return [*control_chain_action, *extra_action]

    def _is_valid_ik_solution(
        self,
        candidate: Sequence[float],
        seed: Sequence[float],
        *,
        p_target: agx.Vec3,
        rot_target: agx.Quat,
    ) -> bool:
        if len(candidate) != len(seed) or len(candidate) != len(self.chain_joints):
            return False

        max_joint_delta = self.config.ik_max_joint_delta
        if max_joint_delta is not None and any(
            abs(value - seed_value) > max_joint_delta for value, seed_value in zip(candidate, seed, strict=True)
        ):
            return False

        limit_tolerance = self.config.ik_joint_limit_tolerance
        for joint, value in zip(self.chain_joints, candidate, strict=True):
            position = joint.affine.map(value)
            lower, upper = joint.range_limit
            if position < lower - limit_tolerance or position > upper + limit_tolerance:
                return False

        position_error, rotation_error = self.kinematic_chain.compute_pose_error_b(
            candidate,
            p_target=p_target,
            rot_target=rot_target,
        )
        return (
            position_error <= self.config.ik_position_tolerance and rotation_error <= self.config.ik_rotation_tolerance
        )

    def ee_to_joint_space_action(
        self,
        ee_pose: Sequence[float],
        init_guess: Sequence[float] | None = None,
        *,
        init_guess_space: InitGuessSpace = "action",
        converted_action_scale: float | Sequence[float] = 1.0,
        converted_action_offset: float | Sequence[float] = 0.0,
        **kwargs,
    ) -> list[float] | None:
        """Convert an end-effector action into a joint-space action.

        The input uses the environment's end-effector action space and starts with
        ``[x, y, z, rx, ry, rz]``, where ``[rx, ry, rz]`` is an axis-angle
        rotation vector. Its direction defines the rotation axis and its magnitude
        defines the rotation angle in radians. The action is converted to a pose in
        the kinematic-chain base frame, solved through inverse kinematics, and
        returned with the converted scaling and offset in the new joint-action space.
        Non-chain action values are passed through unchanged.

        Returns ``None`` if inverse kinematics fails.
        """
        if len(ee_pose) < 6:
            raise ValueError(f"Expected ee_pose to start with [x, y, z, rx, ry, rz], got {len(ee_pose)} values.")

        # Transform from action space to control space
        extra_action = list(ee_pose[6:])
        ee_action_pose = ee_pose[:6]
        term, _start, _end = self._ee_action_term()
        ee_control_pose = self._apply_action_term_transform(term, ee_action_pose)

        # Perform IK
        joint_control_targets = self.ee_to_joint_space(
            ee_pose=ee_control_pose,
            init_guess=init_guess,
            init_guess_space=init_guess_space,
            converted_action_scale=converted_action_scale,
            converted_action_offset=converted_action_offset,
        )
        if joint_control_targets is None:
            return None

        # Transform from control space to new action space
        joint_action = self._invert_new_action_term_transform(
            joint_control_targets,
            scale=converted_action_scale,
            offset=converted_action_offset,
        )
        return [*joint_action, *extra_action]

    def joint_positions_to_ik_seed(self, joint_positions: Mapping[str, float]) -> list[float]:
        """Build an IK seed from physical chain joint positions.

        The returned values can be supplied as ``init_guess`` to
        :meth:`ee_to_joint_space`. ``joint_positions`` uses the articulation's
        public joint-position convention, not AGX constraint coordinates.
        """
        missing = [name for name in self.chain_joint_names if name not in joint_positions]
        if missing:
            raise ValueError(f"Joint-position seed is missing kinematic-chain joints: {missing}.")

        return [joint_positions[name] for name in self.chain_joint_names]

    def absolute_to_relative_action(
        self, action: Sequence[float], state: Sequence[float] | None = None, **kwargs
    ) -> list[float]:
        """Convert an absolute action to a relative action.

        Joint-space actions are computed component-wise relative to the current state.

        For end-effector actions, position and auxiliary components are computed
        relative to the corresponding state values. Orientation is composed using
        axis-angle rotations as ``relative = absolute * current^-1``.

        If ``state`` is not provided, the current joint positions of the
        kinematic chain are used.
        """
        if state is None:
            state = self._current_chain_q()
        if not self.actions_are_in_ee_space:
            return list(np.asarray(action) - np.asarray(state[: len(action)]))

        current_ee = self.joint_space_to_ee(state)

        rel_pos = np.asarray(action[:3]) - np.asarray(current_ee[:3])

        action_rot_quat = agx_math.quat_from_angle_axis(agx.Vec3(*action[3:6]))
        current_rot_quat = agx_math.quat_from_angle_axis(agx.Vec3(*current_ee[3:6]))
        rel_rot_quat = action_rot_quat * current_rot_quat.inverse()
        angle, axis = agx_math.angle_axis_from(rel_rot_quat)
        rel_rot_vec = axis * angle

        rel_extra_action = np.asarray(action[6:]) - np.asarray(state[6 : len(action)])
        return [*rel_pos, *rel_rot_vec, *rel_extra_action]

    def relative_to_absolute_action(
        self, action: Sequence[float], state: Sequence[float] | None = None, **kwargs
    ) -> list[float]:
        """Convert a relative action to an absolute action.

        Joint-space actions are added component-wise to the current state.

        For end-effector actions, position and auxiliary components are added to
        the corresponding state values. Orientation is composed using axis-angle
        rotations as ``absolute = relative * current``.

        If ``state`` is not provided, the current joint positions of the
        kinematic chain are used.
        """
        if state is None:
            state = self._current_chain_q()
        if not self.actions_are_in_ee_space:
            return list(np.asarray(action) + np.asarray(state[: len(action)]))

        current_ee = self.joint_space_to_ee(state)

        abs_pos = np.asarray(action[:3]) + np.asarray(current_ee[:3])

        action_rot_quat = agx_math.quat_from_angle_axis(agx.Vec3(*action[3:6]))
        current_rot_quat = agx_math.quat_from_angle_axis(agx.Vec3(*current_ee[3:6]))
        abs_rot_quat = action_rot_quat * current_rot_quat
        angle, axis = agx_math.angle_axis_from(abs_rot_quat)
        abs_rot_vec = axis * angle

        abs_extra_action = np.asarray(action[6:]) + np.asarray(state[6 : len(action)])
        return [*abs_pos, *abs_rot_vec, *abs_extra_action]

    def _chain_q_from_init_guess(
        self,
        init_guess: Sequence[float] | None,
        init_guess_space: InitGuessSpace = "joint_pos",
        converted_action_scale: float | Sequence[float] = 1.0,
        converted_action_offset: float | Sequence[float] = 0.0,
    ) -> list[float]:
        if init_guess is None or init_guess_space is None:
            return self._current_chain_q()

        init_guess = init_guess[: len(self.chain_joint_names)]
        if init_guess_space == "action":
            init_guess = self._apply_new_action_term_transform(
                init_guess, converted_action_scale, converted_action_offset
            )

        if init_guess_space == "rel_init_joint_pos":
            default_positions = self.robot.cfg.init_state.joint_pos or {}
            chain_to_interface = self.joint_interface_name_by_agx_joint_name
            init_guess = [
                value + default_positions.get(chain_to_interface.get(name, name), 0.0)
                for name, value in zip(self.chain_joint_names, init_guess, strict=True)
            ]

        return self._inv_affine_map(init_guess)

    def _current_chain_q(self) -> list[float]:
        chain_joint_names = self.chain_joint_names
        chain_to_interface = self.joint_interface_name_by_agx_joint_name
        interface_joint_names = tuple(chain_to_interface.get(name, name) for name in chain_joint_names)
        missing = [name for name in interface_joint_names if name not in self.robot.joint_interface.joints]
        if missing:
            raise RuntimeError(f"Kinematic chain joints not found in joint interface: {missing}.")
        return [
            self.robot.joint_interface.joints[name].affine.inv_map(self.robot.joint_interface.joints[name].position)
            for name in interface_joint_names
        ]

    def _chain_action_term(self):
        if self._env is None:
            raise RuntimeError("AgxCaveRobot is not connected.")

        chain_joint_names = self.chain_joint_names
        joint_interface_names = self.robot.joint_interface.joints

        joint_interface_names = tuple(
            self.joint_interface_name_by_agx_joint_name.get(name, name) for name in chain_joint_names
        )
        start = 0
        for term in self.env.unwrapped.action_manager._terms.values():
            end = start + term.action_dim
            if tuple(term.action_names or ()) == joint_interface_names:
                return term, start, end
            start = end

        raise RuntimeError(
            f"Could not find action term matching kinematic chain joints {chain_joint_names}. "
            f"Available action terms: {self.env.unwrapped.action_manager.active_terms}"
        )

    def _ee_action_term(self):
        if self._env is None:
            raise RuntimeError("AgxCaveRobot is not connected.")

        chain_joint_names = self.chain_joint_names
        start = 0
        for term in self.env.unwrapped.action_manager._terms.values():
            end = start + term.action_dim
            if isinstance(term, TaskSpaceAction) and term.joint_names == tuple([
                self.joint_interface_name_by_agx_joint_name[name] for name in self.chain_joint_names
            ]):
                return term, start, end
            start = end

        raise RuntimeError(
            f"Could not find end-effector action term matching kinematic chain joints {chain_joint_names}. "
            f"Available action terms: {self.env.unwrapped.action_manager.active_terms}"
        )

    def _apply_action_term_transform(self, action_term, action) -> list[float]:

        scale = getattr(action_term, "_scale", 1.0)
        offset = getattr(action_term, "_offset", 0.0)

        if hasattr(scale, "detach"):
            scale = scale.detach().cpu().numpy()
        if hasattr(offset, "detach"):
            offset = offset.detach().cpu().numpy()

        action_array = np.asarray(action, dtype=np.float32)
        scale_array = np.asarray(scale, dtype=np.float32)
        offset_array = np.asarray(offset, dtype=np.float32)

        try:
            return (action_array * scale_array + offset_array).tolist()
        except ValueError as exc:
            raise ValueError(
                f"Action shape {action_array.shape} is incompatible with action-term scale shape "
                f"{scale_array.shape} and offset shape {offset_array.shape}."
            ) from exc

    def _apply_new_action_term_transform(
        self,
        action: Sequence[float],
        scale: float | Sequence[float] = 1.0,
        offset: float | Sequence[float] = 0.0,
    ) -> list[float]:
        action_array = np.asarray(action, dtype=np.float32)
        scale_array = np.asarray(scale, dtype=np.float32)
        offset_array = np.asarray(offset, dtype=np.float32)
        try:
            result = action_array * scale_array + offset_array
        except ValueError as exc:
            raise ValueError(
                f"Action shape {action_array.shape} is incompatible with "
                f"action-term scale shape {scale_array.shape} and "
                f"offset shape {offset_array.shape}."
            ) from exc

        return result.tolist()

    def _invert_new_action_term_transform(
        self,
        action: Sequence[float],
        scale: float | Sequence[float] = 1.0,
        offset: float | Sequence[float] = 0.0,
    ) -> list[float]:
        action_array = np.asarray(action, dtype=np.float32)
        scale_array = np.asarray(scale, dtype=np.float32)
        offset_array = np.asarray(offset, dtype=np.float32)

        if np.any(scale_array == 0):
            raise ValueError("Cannot invert an action-term transform with a zero scale.")

        try:
            result = (action_array - offset_array) / scale_array
        except ValueError as exc:
            raise ValueError(
                f"Action shape {action_array.shape} is incompatible with "
                f"action-term scale shape {scale_array.shape} and "
                f"offset shape {offset_array.shape}."
            ) from exc

        return result.tolist()

    def _inv_affine_map(self, q):
        joints = self.chain_joints
        return [joint.affine.inv_map(q_value) for joint, q_value in zip(joints, q, strict=True)]

    def _apply_affine_map(
        self,
        q,
    ):
        joints = self.chain_joints
        return [joint.affine.map(q_value) for joint, q_value in zip(joints, q, strict=True)]
