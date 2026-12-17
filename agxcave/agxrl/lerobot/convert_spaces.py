"""Utilities for transforming actions between action spaces."""

import math
from collections.abc import Sequence
from typing import Any, Literal

import agx
import numpy as np
import torch
from numpy.typing import ArrayLike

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
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.mdp.actions.tool_rotation import (
    invert_relative_tool_rotation,
    resolve_relative_tool_rotation,
    rotation_matches,
)
from agxcave.agxenvs.utils import agx_math

InitGuessTypes = Literal["action", "joint_pos", "rel_init_joint_pos"] | None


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


def _rotation_bounds_in_radians(
    bounds: ActionBounds, scale: float | Sequence[float], offset: float | Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(bounds, dict):
        raise ValueError("Pose actions require a single action_bounds pair.")
    low, high = np.asarray(bounds, dtype=np.float32)
    if not low <= high:
        raise ValueError("Pose action_bounds must satisfy low <= high.")

    rotation_scale = np.broadcast_to(np.asarray(scale, dtype=np.float32), (6,))[3:]
    rotation_offset = np.broadcast_to(np.asarray(offset, dtype=np.float32), (6,))[3:]
    if np.any(rotation_scale == 0):
        raise ValueError("Cannot invert an action-term transform with a zero scale.")

    # A negative scale reverses the order of the endpoints on that axis.
    first = low * rotation_scale + rotation_offset
    second = high * rotation_scale + rotation_offset
    return np.minimum(first, second), np.maximum(first, second)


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
        relative_pose = np.asarray(processed_action[:3]) - np.asarray(current_pos)
        scale = self._converted_action_scale
        offset = self._converted_action_offset
        rotation_check = None
        if isinstance(self.cfg, TaskSpacePoseActionCfg):
            tilt_frame = target_tilt_frame if target_tilt_frame is not None else self.cfg.tilt_frame
            heading = q[0] if tilt_frame == "heading" else 0.0
            action_quat = agx_math.quat_from_angle_axis(agx.Vec3(*processed_action[3:6]))
            bounds = self.cfg.action_bounds if target_action_bounds is None else target_action_bounds
            delta = invert_relative_tool_rotation(
                current_quat,
                action_quat,
                tilt_frame,
                heading,
                bounds=_rotation_bounds_in_radians(bounds, scale, offset),
            )
            if delta is None:
                raise UnrepresentableRotationError(
                    f"Could not match the target orientation within destination rotation action bounds {bounds}."
                )
            relative_pose = np.concatenate((relative_pose, np.asarray(delta)))
            rotation_check = (action_quat, tilt_frame, heading, bounds)

        converted_action = _invert_new_action_term_transform(relative_pose, scale, offset)
        if rotation_check is not None:
            action_quat, tilt_frame, heading, bounds = rotation_check
            # Undoing the float32 transform can round an endpoint just outside the action space.
            low, high = np.asarray(bounds, dtype=np.float32)
            converted_action[3:] = np.clip(converted_action[3:], low, high).tolist()
            stored_delta = _apply_new_action_term_transform(converted_action, scale, offset)[3:]
            rotation = resolve_relative_tool_rotation(current_quat, agx.Vec3(*stored_delta), tilt_frame, heading)
            if not rotation_matches(rotation, action_quat):
                raise UnrepresentableRotationError("The float32 action cannot reproduce the target orientation.")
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
