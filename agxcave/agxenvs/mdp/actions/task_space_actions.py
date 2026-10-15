from __future__ import annotations

import logging
import math
from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, Sequence

import agx
import numpy as np
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionAcceptance, ActionTerm
from agxcave.agxenvs.utils import agx_math

from .ik_methods import HybridTarget

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

    from . import actions_cfg
    from .ik_methods import BaseIKMethod

logger = logging.getLogger(__name__)


class TaskSpaceAction[TargetT](ActionTerm):
    """Base class for task-space actions driven by a kinematic chain."""

    ACTION_DIM: ClassVar[int]
    """Number of input action components, defined by each concrete action class."""

    cfg: actions_cfg.TaskSpaceActionCfg
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _scale: torch.Tensor
    """The scaling factor applied to the input action."""
    _ik_method: BaseIKMethod[TargetT]
    """IK method consuming the same target type as this action."""
    _target: TargetT
    """Resolved command, initialized from initial_target and updated by each concrete action."""

    def __init__(self, cfg: actions_cfg.TaskSpaceActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        asset_joints = self._asset.joint_interface.joints

        self._chain = self._asset.kinematic_chains[cfg.chain_name]
        self._joint_names = self._resolve_joint_names()
        self._joints = {jname: asset_joints[jname] for jname in self._joint_names}
        self._num_joints = len(self._joints)
        self._use_relative_targets = self.cfg.use_relative_targets
        self._ik_method = self.cfg.method.class_type(self.cfg.method, self._chain)

        self._initialize_action()
        self._target = self.initial_target

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self.raw_actions)
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED

        if isinstance(cfg.scale, (float, int)):
            self._scale = torch.full((self.action_dim,), float(cfg.scale), device=self.device)
        else:
            if len(cfg.scale) != self.action_dim:
                raise ValueError(f"Task-space scale must have length {self.action_dim}, got {len(cfg.scale)}.")
            self._scale = torch.tensor(cfg.scale, device=self.device)

    def _initialize_action(self) -> None:
        """Initialize action-specific state after resolving the chain and joints."""

    @property
    @abstractmethod
    def initial_target(self) -> TargetT:
        """Return the target used on initialization and reset."""
        raise NotImplementedError

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def action_dim(self) -> int:
        return self.ACTION_DIM

    @property
    def action_was_accepted(self) -> ActionAcceptance:
        return self._action_was_accepted

    def reset(self) -> None:
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED
        self._target = self.initial_target

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        torch.mul(self._raw_actions, self._scale, out=self._processed_actions)
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED

    def _resolve_joint_names(self) -> tuple[str, ...]:
        prefix = f"{self._asset.cfg.plx_cfg.get_full_model_name()}."

        chain_joint_names = tuple(joint.getName().removeprefix(prefix) for joint in self._chain.controllable_joints)

        interface_name_by_constraint_name = {
            joint.constraints.main.getName().removeprefix(prefix): interface_name
            for interface_name, joint in self._asset.joint_interface.joints.items()
        }

        missing = [name for name in chain_joint_names if name not in interface_name_by_constraint_name]
        if missing:
            raise RuntimeError(f"Kinematic chain joints not found in joint interface: {missing}.")

        return tuple(interface_name_by_constraint_name[name] for name in chain_joint_names)

    def _get_current_q(self) -> list[float]:
        return [joint.affine.inv_map(joint.position) for joint in self._joints.values()]

    def _resolve_position_target_b(self, current_pos_b: agx.Vec3) -> agx.Vec3:
        command_pos = self._processed_actions.tolist()[:3]
        command_pos_agx = agx.Vec3(*command_pos)
        if self._use_relative_targets:
            return command_pos_agx + current_pos_b
        return command_pos_agx

    def _resolve_rotation_target_b(self, current_rot_b: agx.Quat) -> agx.Quat:
        command_rot = self._processed_actions.tolist()[3:]
        command_rot_agx = agx.Vec3(*command_rot)
        delta_quat_b = agx_math.quat_from_angle_axis(command_rot_agx)
        if self._use_relative_targets:
            return delta_quat_b * current_rot_b
        return delta_quat_b

    def _record_ik_result(self, candidate: Sequence[float] | None) -> None:
        if candidate is None:
            self._action_was_accepted = ActionAcceptance.REJECTED
            logger.debug(
                "Action %s was rejected because no valid inverse kinematics solution was found.",
                self._raw_actions,
            )
        elif self._action_was_accepted == ActionAcceptance.NOT_EVALUATED:
            self._action_was_accepted = ActionAcceptance.ACCEPTED


class TaskSpacePositionAction(TaskSpaceAction[agx_math.AgxPose]):
    """Command end-effector position in the chain base frame.

    Relative commands add a delta to the position measured when processed.
    Both modes hold the orientation measured at that time through the inner
    physics steps.
    """

    cfg: actions_cfg.TaskSpacePositionActionCfg
    ACTION_DIM = 3

    @property
    def initial_target(self) -> agx_math.AgxPose:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        rotation, position = self._chain.compute_FK_b(q=self._get_current_q())
        self._target = (agx.Quat(*rotation), self._resolve_position_target_b(position))

    def apply_actions(self) -> None:
        q = self._get_current_q()
        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class TaskSpacePoseAction(TaskSpaceAction[agx_math.AgxPose]):
    """Command end-effector pose in the chain base frame.

    Relative commands apply a delta to the pose measured when processed.
    Both modes hold the resolved target through the inner physics steps.
    Each new relative action references the latest measured pose.
    """

    cfg: actions_cfg.TaskSpacePoseActionCfg
    ACTION_DIM = 6

    @property
    def initial_target(self) -> agx_math.AgxPose:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        rotation, position = self._chain.compute_FK_b(q=self._get_current_q())
        self._target = (self._resolve_rotation_target_b(rotation), self._resolve_position_target_b(position))

    def apply_actions(self) -> None:
        q = self._get_current_q()
        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class TaskSpaceLinearVelocityAction(TaskSpaceAction[agx_math.AgxTwist]):
    """Command end-effector linear velocity [vx, vy, vz]."""

    cfg: actions_cfg.TaskSpaceLinearVelocityActionCfg
    ACTION_DIM = 3

    @property
    def initial_target(self) -> agx_math.AgxTwist:
        return agx.Vec3(), agx.Vec3()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._target = (agx.Vec3(*self._processed_actions.tolist()), agx.Vec3())

    def apply_actions(self) -> None:
        q = self._get_current_q()

        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.scale * value
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)


class TaskSpaceTwistAction(TaskSpaceAction[agx_math.AgxTwist]):
    """Command end-effector twist [vx, vy, vz, wx, wy, wz]."""

    cfg: actions_cfg.TaskSpaceTwistActionCfg
    ACTION_DIM = 6

    @property
    def initial_target(self) -> agx_math.AgxTwist:
        return agx.Vec3(), agx.Vec3()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        command = self._processed_actions.tolist()
        self._target = (agx.Vec3(*command[:3]), agx.Vec3(*command[3:]))

    def apply_actions(self) -> None:
        q = self._get_current_q()

        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.scale * value
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)


class CylindricalTaskSpaceActionBase[TargetT](TaskSpaceAction[TargetT]):
    """Base class for cylindrical actions centered on a configured joint attachment."""

    cfg: (
        actions_cfg.CylindricalTaskSpaceActionCfg
        | actions_cfg.BoomTipPositionActionCfg
        | actions_cfg.BoomTipVelocityActionCfg
    )

    def __init__(
        self,
        cfg: (
            actions_cfg.CylindricalTaskSpaceActionCfg
            | actions_cfg.BoomTipPositionActionCfg
            | actions_cfg.BoomTipVelocityActionCfg
        ),
        env: ManagerBasedEnv,
    ) -> None:
        super().__init__(cfg, env)
        try:
            origin_joint = self._asset.joint_interface.joints[cfg.cylindrical_origin_joint_name]
        except KeyError as error:
            raise ValueError(
                f"Cylindrical origin joint {cfg.cylindrical_origin_joint_name!r} was not found on asset "
                f"{cfg.asset_name!r}."
            ) from error
        self._cylindrical_origin_constraint = origin_joint.constraints.main

    def _cylindrical_frame_b(self) -> agx.AffineMatrix4x4:
        """Return the selected attachment transform relative to the chain base."""
        index = self.cfg.cylindrical_origin_attachment_index
        constraint = self._cylindrical_origin_constraint
        attachment_transform = constraint.getAttachment(index).getFrame().getMatrix()
        body = constraint.getBodyAt(index)
        # Constraint attachment frames are relative to their owning body.
        # AGX composes transforms using row vectors; a null body denotes world.
        if body is not None:
            attachment_transform = attachment_transform * body.getFrame().getMatrix()
        return attachment_transform * self._chain.base_transform_w.inverse()

    def _cylindrical_origin_b(self) -> agx.Vec3:
        return self._cylindrical_frame_b().getTranslate()

    def _cylindrical_vector_to_b(self, vector: agx.Vec3) -> agx.Vec3:
        """Transform a vector in the cylindrical-origin frame to the chain base frame."""
        return self._cylindrical_frame_b().transformVector(vector)

    def _vector_b_to_cylindrical(self, vector: agx.Vec3) -> agx.Vec3:
        """Transform a vector in the chain base frame to the cylindrical-origin frame."""
        return self._cylindrical_frame_b().inverse().transformVector(vector)

    @staticmethod
    def _cylindrical_to_cartesian(cylindrical: agx.Vec3) -> agx.Vec3:
        radius = cylindrical.x()
        theta = cylindrical.y()
        return agx.Vec3(radius * math.cos(theta), radius * math.sin(theta), cylindrical.z())

    @staticmethod
    def _cartesian_to_cylindrical(position: agx.Vec3) -> agx.Vec3:
        return agx.Vec3(math.hypot(position.x(), position.y()), math.atan2(position.y(), position.x()), position.z())


class CylindricalTaskSpaceAction(CylindricalTaskSpaceActionBase[agx_math.AgxPose]):
    """Command end-effector position as ``[r, θ, z]`` in the cylindrical-origin frame.

    The cylindrical position is converted to Cartesian coordinates before it is
    passed to inverse kinematics. Relative commands are added to the current
    cylindrical position. θ is measured in radians from the origin-frame
    x-axis towards the origin-frame y-axis.
    """

    cfg: actions_cfg.CylindricalTaskSpaceActionCfg
    ACTION_DIM = 3

    @property
    def initial_target(self) -> agx_math.AgxPose:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        rotation, current_position = self._chain.compute_FK_b(q=self._get_current_q())
        origin_b = self._cylindrical_origin_b()
        target_cylindrical = agx.Vec3(*self._processed_actions.tolist())
        if self._use_relative_targets:
            current_position_c = self._vector_b_to_cylindrical(current_position - origin_b)
            target_cylindrical = target_cylindrical + self._cartesian_to_cylindrical(current_position_c)
        target_position_b = origin_b + self._cylindrical_vector_to_b(self._cylindrical_to_cartesian(target_cylindrical))
        self._target = (agx.Quat(*rotation), target_position_b)

    def apply_actions(self) -> None:
        q = self._get_current_q()
        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


# TODO: Move BoomTipActions to their own file.
class BoomTipActionBase[TargetT](CylindricalTaskSpaceActionBase[TargetT]):
    """Common setup for boom-tip actions with a directly commanded theta joint.

    The selected attachment defines the origin and vertical axis. Radial
    directions come from FK, without assuming a slew sign or azimuth offset.
    """

    cfg: actions_cfg.BoomTipPositionActionCfg | actions_cfg.BoomTipVelocityActionCfg

    def _initialize_action(self) -> None:
        super()._initialize_action()
        try:
            self._theta_joint_index = self.joint_names.index(self.cfg.theta_joint_name)
        except ValueError as error:
            raise ValueError(
                f"theta joint {self.cfg.theta_joint_name!r} is not controlled by chain {self.cfg.chain_name!r}."
            ) from error

    def _radial_direction_b(self, position_b: agx.Vec3, origin_b: agx.Vec3, z_axis_b: agx.Vec3) -> agx.Vec3:
        offset_b = np.array(list(position_b - origin_b))
        z_axis = np.array(list(z_axis_b))
        radial_b = offset_b - np.dot(offset_b, z_axis) * z_axis
        radius = np.linalg.norm(radial_b)
        if radius < 1e-9:
            raise RuntimeError("Cannot determine radial direction when the tip lies on the slew axis.")
        return agx.Vec3(*(radial_b / radius))


class BoomTipVelocityAction(BoomTipActionBase[HybridTarget[agx_math.AgxTwist]]):
    """Command end-effector velocity as ``[r_dot, theta_dot, z_dot]``.

    ``theta_dot`` directly commands ``theta_joint_name``. Radial and vertical
    velocity are solved with the theta joint removed from the Jacobian.
    """

    cfg: actions_cfg.BoomTipVelocityActionCfg
    ACTION_DIM = 3

    @property
    def initial_target(self) -> HybridTarget[agx_math.AgxTwist]:
        return HybridTarget({self._theta_joint_index: 0.0}, (agx.Vec3(), agx.Vec3()))

    def reset(self) -> None:
        super().reset()
        self._processed_actions.zero_()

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
        self._target = HybridTarget(
            {self._theta_joint_index: theta_velocity},
            (linear_velocity_b, agx.Vec3()),
        )
        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.scale * value
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)


class BoomTipPositionAction(BoomTipActionBase[HybridTarget[agx_math.AgxPose]]):
    """Control the boom tip with ``[r, theta, z]`` position commands.

    ``theta`` directly targets ``theta_joint_name``. FK at that joint target
    determines the radial direction. Radial and vertical position are solved
    with the theta joint removed from the Jacobian.
    """

    cfg: actions_cfg.BoomTipPositionActionCfg
    ACTION_DIM = 3

    @property
    def initial_target(self) -> HybridTarget[agx_math.AgxPose]:
        q_current = self._get_current_q()
        return HybridTarget(
            {self._theta_joint_index: q_current[self._theta_joint_index]},
            self._chain.compute_FK_b(q=q_current),
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        q_current = self._get_current_q()
        rotation, current_position = self._chain.compute_FK_b(q=q_current)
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
        self._target = HybridTarget(
            {self._theta_joint_index: theta},
            (agx.Quat(*rotation), origin_b + radius * radial_b + z * z_axis_b),
        )

    def apply_actions(self) -> None:
        q_current = self._get_current_q()
        candidate = self._ik_method.compute_joint_targets(q_current=q_current, target=self._target)
        self._record_ik_result(candidate)

        joint_positions = q_current if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value)
            for name, value in zip(self._joints, joint_positions, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)
