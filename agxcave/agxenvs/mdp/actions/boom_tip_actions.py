from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import agx
import numpy as np
import torch

from .ik_objectives import BOOM_TIP_POSITION, BOOM_TIP_VELOCITY
from .task_space_actions import TaskSpaceAction

if TYPE_CHECKING:
    from . import actions_cfg


@dataclass(frozen=True)
class BoomTipPositionTarget:
    """Tip position in the chain base frame (m) and prescribed slew angle (rad)."""

    slew_joint_index: int
    slew_position: float
    position_b: agx.Vec3


@dataclass(frozen=True)
class BoomTipVelocityTarget:
    """Tip velocity in the chain base frame (m/s), produced by the non-slew joints.

    The slew joint is controlled independently by slew_velocity (rad/s).
    """

    slew_joint_index: int
    slew_velocity: float
    linear_velocity_b: agx.Vec3


class BoomTipActionBase[TargetT](TaskSpaceAction[TargetT]):
    """Common setup for boom-tip actions with a directly commanded theta joint.

    The joint attachment defines the origin and vertical axis. Radial
    directions come from FK, without assuming a slew sign or offset.
    """

    cfg: actions_cfg.BoomTipPositionActionCfg | actions_cfg.BoomTipVelocityActionCfg

    def _initialize_action(self) -> None:
        super()._initialize_action()
        try:
            self._theta_joint_index = self.joint_names.index(self.cfg.slew_joint_name)
        except ValueError as error:
            raise ValueError(
                f"Slew joint {self.cfg.slew_joint_name!r} is not controlled by chain {self.cfg.chain_name!r}."
            ) from error
        self._slew_constraint = self._joints[self.cfg.slew_joint_name].constraints.main

    def _cylindrical_frame_b(self) -> agx.AffineMatrix4x4:
        """Return the joint attachment transform in the chain base frame."""
        constraint = self._slew_constraint
        attachment_transform = constraint.getAttachment(0).getFrame().getMatrix()
        body = constraint.getBodyAt(0)
        # Constraint attachment frames are relative to their owning body.
        # AGX composes transforms using row vectors; a null body denotes world.
        if body is not None:
            attachment_transform = attachment_transform * body.getFrame().getMatrix()
        return attachment_transform * self._chain.base_transform_w.inverse()

    def _radial_direction_b(self, position_b: agx.Vec3, origin_b: agx.Vec3, z_axis_b: agx.Vec3) -> agx.Vec3:
        offset_b = np.array(list(position_b - origin_b))
        z_axis = np.array(list(z_axis_b))
        radial_b = offset_b - np.dot(offset_b, z_axis) * z_axis
        radius = np.linalg.norm(radial_b)
        if radius < 1e-9:
            raise RuntimeError("Cannot determine radial direction when the tip lies on the slew axis.")
        return agx.Vec3(*(radial_b / radius))


class BoomTipPositionAction(BoomTipActionBase[BoomTipPositionTarget]):
    """Control the boom tip with ``[r, theta, z]`` position commands.

    ``theta`` directly targets ``slew_joint_name``. FK at that joint target
    determines the radial direction. Radial and vertical position are solved
    with the theta joint removed from the Jacobian.
    """

    cfg: actions_cfg.BoomTipPositionActionCfg
    ACTION_DIM = 3

    IK_OBJECTIVE = BOOM_TIP_POSITION

    @property
    def current_cylindrical_position(self) -> agx.Vec3:
        """Measured ``[r, theta, z]`` in command units, with theta from the slew joint."""
        q = self._get_current_q()
        _, position_b = self._chain.compute_FK_b(q=q)
        position = self._cylindrical_frame_b().inverse().transformPoint(position_b)
        radius = agx.Vec3(position.x(), position.y(), 0.0).length()
        return agx.Vec3(radius, q[self._theta_joint_index], position.z())

    @property
    def initial_target(self) -> BoomTipPositionTarget:
        q_current = self._get_current_q()
        return BoomTipPositionTarget(
            self._theta_joint_index, q_current[self._theta_joint_index], self._chain.compute_FK_b(q=q_current)[1]
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        q_current = self._get_current_q()
        _, current_position = self._chain.compute_FK_b(q=q_current)
        reference_b = self._cylindrical_frame_b()
        origin_b = reference_b.getTranslate()
        z_axis_b = reference_b.transformVector(agx.Vec3.Z_AXIS())
        radius, theta, z = self._processed_actions.tolist()
        if self._use_relative_targets:
            offset_b = np.array(list(current_position - origin_b))
            z_axis = np.array(list(z_axis_b))
            current_z = float(np.dot(offset_b, z_axis))
            radius += float(np.linalg.norm(offset_b - current_z * z_axis))
            z += current_z
            theta += q_current[self._theta_joint_index]
        q_target = list(q_current)
        q_target[self._theta_joint_index] = theta
        _, position_at_theta_b = self._chain.compute_FK_b(q=q_target)
        radial_b = self._radial_direction_b(position_at_theta_b, origin_b, z_axis_b)
        self._target = BoomTipPositionTarget(
            self._theta_joint_index, theta, origin_b + radius * radial_b + z * z_axis_b
        )

    def apply_actions(self) -> None:
        q_current = self._get_current_q()
        candidate = self._ik_method.compute_joint_targets(q_current=q_current, target=self._target)
        self._record_ik_result(candidate)

        joint_positions = q_current if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map_position(value)
            for name, value in zip(self._joints, joint_positions, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class BoomTipVelocityAction(BoomTipActionBase[BoomTipVelocityTarget]):
    """Command end-effector velocity as ``[r_dot, theta_dot, z_dot]``.

    ``theta_dot`` directly commands ``slew_joint_name``. Radial and vertical
    velocity are solved with the theta joint removed from the Jacobian.
    """

    cfg: actions_cfg.BoomTipVelocityActionCfg
    ACTION_DIM = 3

    IK_OBJECTIVE = BOOM_TIP_VELOCITY

    @property
    def initial_target(self) -> BoomTipVelocityTarget:
        return BoomTipVelocityTarget(self._theta_joint_index, 0.0, agx.Vec3())

    def apply_actions(self) -> None:
        q = self._get_current_q()
        radius_velocity, theta_velocity, z_velocity = self._processed_actions.tolist()
        reference_b = self._cylindrical_frame_b()
        z_axis_b = reference_b.transformVector(agx.Vec3.Z_AXIS())
        linear_velocity_b = z_velocity * z_axis_b
        if radius_velocity != 0.0:
            _, position_b = self._chain.compute_FK_b(q=q)
            radial_b = self._radial_direction_b(position_b, reference_b.getTranslate(), z_axis_b)
            linear_velocity_b += radius_velocity * radial_b
        self._target = BoomTipVelocityTarget(self._theta_joint_index, theta_velocity, linear_velocity_b)
        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map_velocity(value)
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)
