"""Utilities for transforming actions between action spaces."""

import math
from collections.abc import Sequence
from typing import Any, Literal

import agx
import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_term_cfg import ActionBounds
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
    TiltFrame,
)
from agxcave.agxenvs.mdp.actions.ik_objectives import POSE
from agxcave.agxenvs.mdp.actions.joint_actions import JointPositionAction
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction, resolve_relative_tool_rotation
from agxcave.agxenvs.utils import agx_math

InitGuessTypes = Literal["action", "joint_pos", "rel_init_joint_pos"] | None
_ROTATION_TOLERANCE = 1e-6  # radians, allowing for float32 dataset orientations


class UnrepresentableRotationError(ValueError):
    """The target orientation could not be matched within the destination action bounds."""


def _apply_new_action_term_transform(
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
    action: ArrayLike,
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


def _inv_affine_map(q: Sequence[float], joints: Sequence[Any] | dict[str, Any]):
    if type(joints) is dict:
        joints = tuple(joints.values())
    return [joint.affine.inv_map_position(q_value) for joint, q_value in zip(joints, q, strict=True)]


def _apply_affine_map(q: Sequence[float], joints: Sequence[Any] | dict[str, Any]):
    if type(joints) is dict:
        joints = tuple(joints.values())
    return [joint.affine.map_position(q_value) for joint, q_value in zip(joints, q, strict=True)]


def _relative_tool_rotation_components(
    current: agx.Quat,
    target: agx.Quat,
    tilt_frame: TiltFrame,
    heading: float,
) -> tuple[agx.Vec3, float]:
    """Invert the live action's rotation convention and report how well the turn is determined."""
    if tilt_frame == "ee":
        angle, axis = agx_math.angle_axis_from(target * current.inverse())
        return axis * angle, 1.0

    z_axis = agx.Vec3(0.0, 0.0, 1.0)
    base_from_current = current.inverse()
    # Removing a trial tool turn leaves a tilt in the base frame. Its quaternion's Z component is
    # z0*cos(turn/2) + z_pi*sin(turn/2). Choose a turn that makes it zero, so the tilt axis is in XY.
    z0 = (base_from_current * target).z()
    z_pi = (base_from_current * agx.Quat(-math.pi, z_axis) * target).z()
    turn_constraint = math.hypot(z0, z_pi)
    turn = 0.0
    if turn_constraint > 1e-12:
        turn = (2.0 * math.atan2(z0, -z_pi) + math.pi) % (2.0 * math.pi) - math.pi

    tilt = base_from_current * agx.Quat(-turn, z_axis) * target
    angle, axis = agx_math.angle_axis_from(tilt)
    tilt_vector = axis * ((angle + math.pi) % (2.0 * math.pi) - math.pi)
    if tilt_frame == "heading":
        tilt_vector = agx.Quat(-heading, z_axis) * tilt_vector
    return agx.Vec3(tilt_vector.x(), tilt_vector.y(), turn), turn_constraint


def _bounded_relative_rotation_action(
    current: agx.Quat,
    target: agx.Quat,
    tilt_frame: TiltFrame,
    heading: float,
    scale: np.ndarray,
    offset: np.ndarray,
    bounds: ActionBounds,
) -> list[float]:
    if isinstance(bounds, dict):
        raise ValueError("Pose actions require a single action_bounds pair.")
    low, high = map(float, np.asarray(bounds, dtype=np.float32))
    if not low <= high:
        raise ValueError("Pose action_bounds must satisfy low <= high.")

    target_quaternion = np.asarray([target.x(), target.y(), target.z(), target.w()])

    def orientation_error(action: np.ndarray) -> np.ndarray:
        delta = agx.Vec3(*(action * scale + offset).tolist())
        rotation = resolve_relative_tool_rotation(current, delta, tilt_frame, heading)
        quaternion = np.asarray([rotation.x(), rotation.y(), rotation.z(), rotation.w()])
        if np.dot(quaternion, target_quaternion) < 0:
            quaternion = -quaternion
        # Twice the quaternion chord distance approximates the angle error near the target.
        return 2 * (quaternion - target_quaternion)

    def matches_target(action: np.ndarray) -> bool:
        return bool(
            np.all((low <= action) & (action <= high))
            and np.linalg.norm(orientation_error(action)) <= _ROTATION_TOLERANCE
        )

    angles, turn_constraint = _relative_tool_rotation_components(current, target, tilt_frame, heading)
    analytic_action = (np.asarray([angles.x(), angles.y(), angles.z()]) - offset) / scale
    # Keep the closed-form solution when the turn is well determined. Near a horizontal tool axis,
    # a small turn constraint can amplify float32 noise and select large, opposing rotations.
    analytic_float32 = analytic_action.astype(np.float32)
    if turn_constraint >= 1e-3 and matches_target(analytic_float32):
        return analytic_float32.tolist()

    neutral = np.clip(-offset / scale, low, high).astype(np.float64)
    if low < high:

        def residual(action: np.ndarray) -> np.ndarray:
            # Prefer small deltas where multiple bounded commands reproduce the same orientation.
            return np.concatenate((orientation_error(action), 1e-5 * (action * scale + offset)))

        solution = least_squares(residual, neutral, bounds=(low, high), gtol=1e-14)
        action = solution.x.astype(np.float32)
        if matches_target(action):
            return action.tolist()

        # A weakly constrained axis may need a larger motion for an accurate match.
        initial = np.clip(analytic_action, low, high)
        solution = least_squares(orientation_error, initial, bounds=(low, high), gtol=1e-14)
        action = solution.x.astype(np.float32)
        if matches_target(action):
            return action.tolist()
    elif matches_target(neutral.astype(np.float32)):
        return neutral.tolist()

    raise UnrepresentableRotationError(
        f"Could not match the target orientation within destination rotation action bounds {bounds}."
    )


class FromTaskSpaceConverter(TaskSpaceAction[agx_math.AgxPose]):
    cfg: TaskSpacePoseActionCfg | TaskSpacePositionActionCfg

    # Position-only conversion preserves the end-effector orientation at the initial IK guess.
    IK_OBJECTIVE = POSE

    @property
    def initial_target(self) -> agx_math.AgxPose:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def __init__(
        self,
        cfg: TaskSpacePoseActionCfg | TaskSpacePositionActionCfg,
        env: ManagerBasedEnv,
        converted_action_scale: Sequence[float] | float = 1.0,
        converted_action_offset: Sequence[float] | float = 0.0,
    ) -> None:
        super().__init__(cfg, env)
        self._converted_action_scale = converted_action_scale
        self._converted_action_offset = converted_action_offset
        self._use_relative_targets = False

    @property
    def action_dim(self) -> int:
        action_type = self.cfg.class_type
        if not issubclass(action_type, TaskSpaceAction):
            raise TypeError(f"Expected TaskSpaceAction class, got {action_type.__name__}.")
        return action_type.ACTION_DIM

    def apply_actions(self) -> None:
        raise NotImplementedError(
            "FromTaskSpaceConverter converts offline actions and cannot apply simulation actions."
        )

    def _get_pose_and_joint_state(
        self,
        state: Sequence[float] | None,
        init_guess_type: InitGuessTypes,
    ) -> tuple[agx.Vec3, agx.Quat, list[float]]:
        q = self._q_from_init_guess(state, init_guess_type)
        quat, pos = self._chain.compute_FK_b(q)
        return pos, quat, q

    def _q_from_init_guess(
        self,
        init_guess: Sequence[float] | None,
        init_guess_type: InitGuessTypes = "joint_pos",
    ) -> list[float]:
        if init_guess is None or init_guess_type is None:
            return self._get_current_q()

        init_guess = init_guess[: len(self.joint_names)]
        if init_guess_type == "action":
            init_guess = _apply_new_action_term_transform(
                init_guess, self._converted_action_scale, self._converted_action_offset
            )

        if init_guess_type == "rel_init_joint_pos":
            default_positions = self._asset.cfg.init_state.joint_pos or {}
            init_guess = [
                value + default_positions.get(name, 0) for name, value in zip(self.joint_names, init_guess, strict=True)
            ]

        return _inv_affine_map(init_guess, self._joints)

    def _resolve_extra_action(self, action: Sequence[float]) -> tuple[list[float], list[float]]:
        if len(action) < self.action_dim:
            expected = "[x, y, z]" if self.action_dim == 3 else "[x, y, z, rx, ry, rz]"
            raise ValueError(f"Expected task-space action to start with {expected}, got {len(action)} values.")
        extra_action = list(action[self.action_dim :])
        task_space_action = list(action[: self.action_dim])
        return task_space_action, extra_action

    def compute_pose_error_b(
        self,
        q: Sequence[float],
        *,
        p_target: agx.Vec3,
        rot_target: agx.Quat,
    ) -> tuple[float, float]:
        rot_actual, pos_actual = self._chain.compute_FK_b(q)
        position_error = (pos_actual - p_target).length()
        rotation_error_quat = rot_actual.inverse() * rot_target
        rotation_error = (rotation_error_quat.getAngle() + math.pi) % (2.0 * math.pi) - math.pi
        return float(position_error), abs(float(rotation_error))

    def transform_space(
        self, ee_pose, init_guess, init_guess_type: InitGuessTypes = "joint_pos", **kwargs
    ) -> list[float] | None:
        ee_pose, extra_action = self._resolve_extra_action(ee_pose)
        q = self._q_from_init_guess(init_guess, init_guess_type)
        ee_quat_current, ee_pos_current = self._chain.compute_FK_b(q=q)
        position_target = self._resolve_position_target_b(ee_pos_current)
        rot_target = (
            ee_quat_current
            if isinstance(self.cfg, TaskSpacePositionActionCfg)
            else self._resolve_rotation_target_b(ee_quat_current)
        )
        candidate = self._chain.compute_IK_b(q_current=q, target_pose=(rot_target, position_target))
        if candidate is None:
            return None
        transformed_action = _apply_affine_map(candidate, self._joints)
        return [*transformed_action, *extra_action]

    def transform_action_space(
        self,
        action: Sequence[float],
        init_guess: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
        **kwargs,
    ) -> list[float] | None:
        ee_pose, extra_action = self._resolve_extra_action(action)
        self.process_actions(torch.tensor(ee_pose))
        processed_pose = self.processed_actions.tolist()
        q = self.transform_space(processed_pose, init_guess, init_guess_type)
        if q is None:
            return None
        joint_action = _invert_new_action_term_transform(q, self._converted_action_scale, self._converted_action_offset)
        return [*joint_action, *extra_action]

    def absolute_to_relative_action(
        self,
        action: Sequence[float],
        state: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
        *,
        target_tilt_frame: TiltFrame | None = None,
        target_action_bounds: ActionBounds | None = None,
        **kwargs,
    ) -> list[float]:
        ee_pose, extra_action = self._resolve_extra_action(action)
        self.process_actions(torch.tensor(ee_pose))
        processed_action = self.processed_actions.tolist()
        current_pos, current_quat, q = self._get_pose_and_joint_state(state, init_guess_type)
        rel_pos = np.asarray(processed_action[:3]) - np.asarray(current_pos)
        scale = self._converted_action_scale
        offset = self._converted_action_offset
        if isinstance(self.cfg, TaskSpacePoseActionCfg):
            tilt_frame = target_tilt_frame if target_tilt_frame is not None else self.cfg.tilt_frame
            heading = q[0] if tilt_frame == "heading" else 0.0
            action_quat = agx_math.quat_from_angle_axis(agx.Vec3(*processed_action[3:6]))
            pose_scale = np.broadcast_to(np.asarray(scale, dtype=np.float32), (self.action_dim,))
            pose_offset = np.broadcast_to(np.asarray(offset, dtype=np.float32), (self.action_dim,))
            rel_position_action = _invert_new_action_term_transform(
                rel_pos.tolist(), pose_scale[:3].tolist(), pose_offset[:3].tolist()
            )
            if np.any(pose_scale[3:] == 0):
                raise ValueError("Cannot invert an action-term transform with a zero scale.")
            bounds = self.cfg.action_bounds if target_action_bounds is None else target_action_bounds
            rel_rotation_action = _bounded_relative_rotation_action(
                current_quat, action_quat, tilt_frame, heading, pose_scale[3:], pose_offset[3:], bounds
            )
            return [*rel_position_action, *rel_rotation_action, *extra_action]

        converted_action = _invert_new_action_term_transform(rel_pos.tolist(), scale, offset)
        return [*converted_action, *extra_action]

    def relative_to_absolute_action(
        self,
        action: Sequence[float],
        state: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
        **kwargs,
    ) -> list[float]:
        ee_pose, extra_action = self._resolve_extra_action(action)
        self.process_actions(torch.tensor(ee_pose))
        processed_action = self.processed_actions.tolist()
        current_pos, current_quat, q = self._get_pose_and_joint_state(state, init_guess_type)
        abs_pos = np.asarray(processed_action[:3]) + np.asarray(current_pos)
        converted_physical_action = list(abs_pos)
        if isinstance(self.cfg, TaskSpacePoseActionCfg):
            tilt_frame = self.cfg.tilt_frame
            heading = q[0] if tilt_frame == "heading" else 0.0
            delta = agx.Vec3(*processed_action[3:6])
            target = resolve_relative_tool_rotation(current_quat, delta, tilt_frame, heading)
            angle, axis = agx_math.angle_axis_from(target)
            converted_physical_action.extend(axis * angle)
        converted_action = _invert_new_action_term_transform(
            converted_physical_action,
            self._converted_action_scale,
            self._converted_action_offset,
        )

        return [*converted_action, *extra_action]


class FromJointSpaceConverter(JointPositionAction):
    def __init__(
        self,
        cfg: JointPositionActionCfg,
        env: ManagerBasedEnv,
        converted_action_scale: Sequence[float] | float = 1.0,
        converted_action_offset: Sequence[float] | float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(cfg, env)
        self._converted_action_scale = converted_action_scale
        self._converted_action_offset = converted_action_offset

        self._chain = self._resolve_kinematic_chain()

    def _resolve_kinematic_chain(self):
        kinematic_chains = self._asset.kinematic_chains
        if len(kinematic_chains) > 1:
            raise NotImplementedError(
                "Support for forward kinematics transforms on robots with more than one "
                "kinematic chain is not yet implemented for AgxCaveRobot."
            )
        return next(iter(kinematic_chains.values()))

    def _resolve_extra_joint(self, q: Sequence[float]) -> tuple[list[float], list[float]]:
        chain_dof = len(self.joint_names)
        if len(q) < chain_dof:
            raise ValueError(f"Expected at least {chain_dof} joint values for the kinematic chain, got {len(q)}.")
        extra_joint = list(q[chain_dof:])
        q = list(q[:chain_dof])
        return q, extra_joint

    def _get_current_q(self) -> list[float]:
        return [joint.affine.inv_map_position(joint.position) for joint in self._joints.values()]

    def _resolve_joint_state(
        self,
        state: Sequence[float] | None,
        init_guess_type: InitGuessTypes,
    ) -> list[float]:
        if state is None:
            return [joint.position for joint in self._joints.values()]

        joint_state = list(state[: len(self.joint_names)])
        if init_guess_type == "rel_init_joint_pos":
            default_positions = self._asset.cfg.init_state.joint_pos or {}
            joint_state = [
                value + default_positions.get(name, 0)
                for name, value in zip(self.joint_names, joint_state, strict=True)
            ]
        return joint_state

    def transform_space(self, q: Sequence[float], **kwargs) -> list[float]:
        q, extra_pos = self._resolve_extra_joint(q)
        agx_q = _inv_affine_map(q, self._joints)
        agx_quat, agx_pos = self._chain.compute_FK_b(agx_q)
        angle, axis = agx_math.angle_axis_from(agx_quat)
        rot_vec = axis * angle
        return [*agx_pos, *rot_vec, *extra_pos]

    def transform_action_space(self, action: Sequence[float], **kwargs) -> list[float]:
        joint_actions, extra_action = self._resolve_extra_joint(action)
        self.process_actions(torch.tensor(joint_actions))
        processed_joint_actions = self.processed_actions.tolist()
        ee_pose = self.transform_space(processed_joint_actions)
        ee_action = _invert_new_action_term_transform(
            ee_pose, scale=self._converted_action_scale, offset=self._converted_action_offset
        )
        return [*ee_action, *extra_action]

    def absolute_to_relative_action(
        self,
        action: Sequence[float],
        state: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
        **kwargs,
    ) -> list[float]:
        joint_action, extra_action = self._resolve_extra_joint(action)
        self.process_actions(torch.tensor(joint_action))
        processed_action = self.processed_actions.tolist()
        joint_state = self._resolve_joint_state(state, init_guess_type)
        relative_action = np.asarray(processed_action) - np.asarray(joint_state)
        converted_action = _invert_new_action_term_transform(
            relative_action,
            self._converted_action_scale,
            self._converted_action_offset,
        )
        return [*converted_action, *extra_action]

    def relative_to_absolute_action(
        self,
        action: Sequence[float],
        state: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
        **kwargs,
    ) -> list[float]:
        joint_action, extra_action = self._resolve_extra_joint(action)
        self.process_actions(torch.tensor(joint_action))
        processed_action = self.processed_actions.tolist()
        joint_state = self._resolve_joint_state(state, init_guess_type)
        absolute_action = np.asarray(processed_action) + np.asarray(joint_state)
        converted_action = _invert_new_action_term_transform(
            absolute_action,
            self._converted_action_scale,
            self._converted_action_offset,
        )
        return [*converted_action, *extra_action]


def create_action_space_converter(
    task: str,
    env: ManagerBasedEnv,
    action_term: str = "arm_action",
    converted_action_scale: Sequence[float] | float = 1.0,
    converted_action_offset: Sequence[float] | float = 0.0,
) -> FromTaskSpaceConverter | FromJointSpaceConverter:
    """Create an offline converter for a configured task action term."""
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(task, device="cpu", headless=True)
    action_term_cfg = getattr(cfg.actions, action_term, None)

    if isinstance(action_term_cfg, (TaskSpacePoseActionCfg, TaskSpacePositionActionCfg)):
        return FromTaskSpaceConverter(
            cfg=action_term_cfg,
            env=env,
            converted_action_scale=converted_action_scale,
            converted_action_offset=converted_action_offset,
        )
    if isinstance(action_term_cfg, JointPositionActionCfg):
        return FromJointSpaceConverter(
            cfg=action_term_cfg,
            env=env,
            converted_action_scale=converted_action_scale,
            converted_action_offset=converted_action_offset,
        )

    actual_name = type(action_term_cfg).__name__ if action_term_cfg is not None else "missing"
    raise RuntimeError(
        f"Action term {action_term!r} has unsupported config type {actual_name}; supported types are "
        "JointPositionActionCfg, TaskSpacePositionActionCfg, and TaskSpacePoseActionCfg."
    )
