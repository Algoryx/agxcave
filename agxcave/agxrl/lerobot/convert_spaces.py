"""Utilities for transforming actions between action spaces."""

import math
from collections.abc import Sequence
from typing import Any, Literal

import agx  # type: ignore
import numpy as np
import torch

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg, TaskSpaceActionCfg
from agxcave.agxenvs.mdp.actions.joint_actions import JointPositionAction
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePoseAction
from agxcave.agxenvs.utils import agx_math

InitGuessTypes = Literal["action", "joint_pos", "rel_init_joint_pos"] | None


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


def _inv_affine_map(q: Sequence[float], joints: Sequence[Any] | dict[str, Any]):
    if type(joints) is dict:
        joints = tuple(joints.values())
    return [joint.affine.inv_map(q_value) for joint, q_value in zip(joints, q, strict=True)]


def _apply_affine_map(q: Sequence[float], joints: Sequence[Any] | dict[str, Any]):
    if type(joints) is dict:
        joints = tuple(joints.values())
    return [joint.affine.map(q_value) for joint, q_value in zip(joints, q, strict=True)]


class FromTaskSpaceConverter(TaskSpacePoseAction):
    def __init__(
        self,
        cfg: TaskSpaceActionCfg,
        env: ManagerBasedEnv,
        ik_position_tolerance: float = 1e-3,
        ik_rotation_tolerance: float = 1e-3,
        ik_max_joint_delta: float | None = 3.141592653589793,
        ik_joint_limit_tolerance: float = 1e-4,
        converted_action_scale: Sequence[float] | float = 1.0,
        converted_action_offset: Sequence[float] | float = 0.0,
    ) -> None:
        super().__init__(cfg, env)
        self._ik_position_tolerance = ik_position_tolerance
        self._ik_rotation_tolerance = ik_rotation_tolerance
        self._ik_max_joint_delta = ik_max_joint_delta
        self._ik_joint_limit_tolerance = ik_joint_limit_tolerance
        self._converted_action_scale = converted_action_scale
        self._converted_action_offset = converted_action_offset
        self._use_relative_targets = False

    def _get_pose(
        self,
        state: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
    ):
        if state is None:
            state = self._get_current_q()
            init_guess_type = None
        q = self._q_from_init_guess(state, init_guess_type)
        quat, pos = self._chain.compute_FK_b(q)
        return pos, quat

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
        if len(action) < 6:
            raise ValueError(f"Expected ee_pose to start with [x, y, z, rx, ry, rz], got {len(action)} values.")
        extra_action = list(action[6:])
        ee_pose = list(action[:6])
        return ee_pose, extra_action

    def _resolve_extra_action_state(
        self,
        action: Sequence[float],
        state: Sequence[float] | None,
    ) -> tuple[list[float], list[float]]:
        extra_action = list(action[6:])
        if not extra_action:
            return [], []
        if state is None:
            raise ValueError("State is required to convert extra end-effector actions.")

        state_start = len(self.joint_names)
        state_end = state_start + len(extra_action)
        if len(state) < state_end:
            raise ValueError(
                f"Expected state to contain {state_end} values for {len(self.joint_names)} arm joints "
                f"and {len(extra_action)} extra action(s), got {len(state)}."
            )
        return extra_action, list(state[state_start:state_end])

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

    def _is_valid_ik_solution(
        self,
        candidate: Sequence[float],
        seed: Sequence[float],
        *,
        p_target: agx.Vec3,
        rot_target: agx.Quat,
    ) -> bool:
        if len(candidate) != len(seed) or len(candidate) != len(self.joint_names):
            return False

        max_joint_delta = self._ik_max_joint_delta
        if max_joint_delta is not None and any(
            abs(value - seed_value) > max_joint_delta for value, seed_value in zip(candidate, seed, strict=True)
        ):
            return False

        limit_tolerance = self._ik_joint_limit_tolerance
        for joint, value in zip(tuple(self._joints.values()), candidate, strict=True):
            position = joint.affine.map(value)
            lower, upper = joint.range_limit
            if position < lower - limit_tolerance or position > upper + limit_tolerance:
                return False

        position_error, rotation_error = self.compute_pose_error_b(
            candidate,
            p_target=p_target,
            rot_target=rot_target,
        )
        return position_error <= self._ik_position_tolerance and rotation_error <= self._ik_rotation_tolerance

    def transform_space(
        self, ee_pose, init_guess, init_guess_type: InitGuessTypes = "joint_pos", **kwargs
    ) -> list[float] | None:
        ee_pose, extra_action = self._resolve_extra_action(ee_pose)
        q = self._q_from_init_guess(init_guess, init_guess_type)
        ee_quat_current, ee_pos_current = self._chain.compute_FK_b(q=q)
        position_target = self._resolve_position_target_b(ee_pos_current)
        rot_target = self._resolve_rotation_target_b(ee_quat_current)
        candidate = self._chain.compute_IK_b(q_current=q, p_target=position_target, rot_target=rot_target)
        if candidate is None or not self._is_valid_ik_solution(
            candidate,
            q,
            p_target=position_target,
            rot_target=rot_target,
        ):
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
        **kwargs,
    ) -> list[float]:
        ee_pose, _ = self._resolve_extra_action(action)
        self.process_actions(torch.tensor(ee_pose))
        processed_action = self.processed_actions.tolist()
        current_pos, current_quat = self._get_pose(state, init_guess_type)
        rel_pos = np.asarray(processed_action[:3]) - np.asarray(current_pos)
        extra_action, extra_state = self._resolve_extra_action_state(action, state)
        rel_extra_action = np.asarray(extra_action) - np.asarray(extra_state)

        action_quat = agx_math.quat_from_angle_axis(agx.Vec3(*(float(value) for value in processed_action[3:6])))
        rel_rot_quat = action_quat * current_quat.inverse()
        angle, axis = agx_math.angle_axis_from(rel_rot_quat)
        rel_rot_vec = axis * angle
        converted_action = _invert_new_action_term_transform(
            [*rel_pos, *rel_rot_vec],
            self._converted_action_scale,
            self._converted_action_offset,
        )

        return [*converted_action, *rel_extra_action]

    def relative_to_absolute_action(
        self,
        action: Sequence[float],
        state: Sequence[float] | None = None,
        init_guess_type: InitGuessTypes = "joint_pos",
        **kwargs,
    ) -> list[float]:
        ee_pose, _ = self._resolve_extra_action(action)
        self.process_actions(torch.tensor(ee_pose))
        processed_action = self.processed_actions.tolist()
        current_pos, current_quat = self._get_pose(state, init_guess_type)
        abs_pos = np.asarray(processed_action[:3]) + np.asarray(current_pos)
        extra_action, extra_state = self._resolve_extra_action_state(action, state)
        abs_extra_action = np.asarray(extra_action) + np.asarray(extra_state)

        action_quat = agx_math.quat_from_angle_axis(agx.Vec3(*(float(value) for value in processed_action[3:6])))
        abs_rot_quat = action_quat * current_quat
        angle, axis = agx_math.angle_axis_from(abs_rot_quat)
        abs_rot_vec = axis * angle
        converted_action = _invert_new_action_term_transform(
            [*abs_pos, *abs_rot_vec],
            self._converted_action_scale,
            self._converted_action_offset,
        )

        return [*converted_action, *abs_extra_action]


class FromJointSpaceConverter(JointPositionAction):
    def __init__(
        self,
        cfg: JointActionCfg,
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
        return [joint.affine.inv_map(joint.position) for joint in self._joints.values()]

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
        extra_state = [] if state is None else state[len(self.joint_names) : len(action)]
        relative_extra_action = np.asarray(extra_action) - np.asarray(extra_state)
        return [*converted_action, *relative_extra_action]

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
        extra_state = [] if state is None else state[len(self.joint_names) : len(action)]
        absolute_extra_action = np.asarray(extra_action) + np.asarray(extra_state)
        return [*converted_action, *absolute_extra_action]


class MissingActionCfgError(Exception):
    def __init__(self, cls):
        super().__init__(f"Task must have a {cls.__name__} configured to convert from this space.")
