from __future__ import annotations

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, Sequence

import agx
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionAcceptance, ActionTerm
from agxcave.agxenvs.utils import agx_math

from .ik_methods import BaseIKMethod
from .ik_objectives import LINEAR_VELOCITY, POSE, POSITION, TWIST, IKObjective

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

    from . import actions_cfg

logger = logging.getLogger(__name__)


def resolve_relative_tool_rotation(
    current: agx.Quat,
    delta: agx.Vec3,
    tilt_frame: actions_cfg.TiltFrame,
    heading: float = 0.0,
) -> agx.Quat:
    """Apply a relative pose command using the configured axes."""
    if tilt_frame == "ee":
        return agx_math.quat_from_angle_axis(delta) * current

    tilt = agx.Vec3(delta.x(), delta.y(), 0.0)
    z_axis = agx.Vec3(0.0, 0.0, 1.0)
    if tilt_frame == "heading":
        tilt = agx.Quat(heading, z_axis) * tilt
    # AGX composes left to right. Turn about tool Z, then tilt about the base axes.
    turn = agx.Quat(delta.z(), z_axis)
    return turn * current * agx_math.quat_from_angle_axis(tilt)


class TaskSpaceAction[TargetT](ActionTerm):
    """Base class for task-space actions driven by a kinematic chain."""

    ACTION_DIM: ClassVar[int]
    """Number of input action components, defined by each concrete action class."""

    cfg: actions_cfg.TaskSpaceActionCfg[TargetT]
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _scale: torch.Tensor
    """The scaling factor applied to the input action."""
    IK_OBJECTIVE: IKObjective[TargetT]
    """Typed target semantics, independent of the configured numerical method."""
    _ik_method: BaseIKMethod[TargetT]
    _target: TargetT
    """Resolved command, initialized from initial_target and updated by each concrete action."""

    def __init__(self, cfg: actions_cfg.TaskSpaceActionCfg[TargetT], env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        asset_joints = self._asset.joint_interface.joints

        self._chain = self._asset.kinematic_chains[cfg.chain_name]
        self._joint_names = self._resolve_joint_names()
        self._joints = {jname: asset_joints[jname] for jname in self._joint_names}
        self._num_joints = len(self._joints)
        self._use_relative_targets = self.cfg.use_relative_targets
        self._ik_method = cfg.method.class_type(cfg.method, self._chain, self.ik_objective)

        self._initialize_action()
        self._target = self.initial_target

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self.raw_actions)
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED

        scale = torch.as_tensor(cfg.scale, dtype=torch.float32, device=self.device)
        if scale.ndim != 0 and scale.shape != (self.action_dim,):
            raise ValueError(f"Task-space scale must have length {self.action_dim}, got {scale.numel()}.")
        self._scale = scale.expand(self.action_dim).clone()

    @property
    def ik_objective(self) -> IKObjective[TargetT]:
        return self.IK_OBJECTIVE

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
        self._raw_actions.zero_()
        self._processed_actions.zero_()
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
        return [joint.affine.inv_map_position(joint.position) for joint in self._joints.values()]

    def _resolve_position_target_b(self, current_pos_b: agx.Vec3) -> agx.Vec3:
        command_pos = self._processed_actions.tolist()[:3]
        command_pos_agx = agx.Vec3(*command_pos)
        if self._use_relative_targets:
            return command_pos_agx + current_pos_b
        return command_pos_agx

    def _resolve_rotation_target_b(self, current_rot_b: agx.Quat, *, heading: float = 0.0) -> agx.Quat:
        command_rot = agx.Vec3(*self._processed_actions.tolist()[3:])
        if self._use_relative_targets:
            return self._resolve_relative_tool_rotation(current_rot_b, command_rot, heading=heading)
        return agx_math.quat_from_angle_axis(command_rot)

    def _resolve_relative_tool_rotation(self, current_rot_b: agx.Quat, delta: agx.Vec3, *, heading: float) -> agx.Quat:
        return agx_math.quat_from_angle_axis(delta) * current_rot_b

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
    When constrain_orientation is True, both modes hold orientation measured
    at that time through the inner physics steps. Otherwise rotation is free.
    """

    cfg: actions_cfg.TaskSpacePositionActionCfg
    ACTION_DIM = 3
    IK_OBJECTIVE = POSE

    @classmethod
    def select_ik_objective(cls, constrain_orientation: bool) -> IKObjective[agx_math.AgxPose]:
        return cls.IK_OBJECTIVE if constrain_orientation else POSITION

    @property
    def ik_objective(self) -> IKObjective[agx_math.AgxPose]:
        return self.select_ik_objective(self.cfg.constrain_orientation)

    @property
    def initial_target(self) -> agx_math.AgxPose:
        rotation, position = self._chain.compute_FK_b(q=self._get_current_q())
        return agx.Quat(*rotation), agx.Vec3(position)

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
            name: self._joints[name].affine.map_position(value) for name, value in zip(self._joints, new_q, strict=True)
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
    IK_OBJECTIVE = POSE

    @property
    def initial_target(self) -> agx_math.AgxPose:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        q = self._get_current_q()
        rotation, position = self._chain.compute_FK_b(q=q)
        heading = q[0] if self.cfg.tilt_frame == "heading" else 0.0
        target_rotation = self._resolve_rotation_target_b(rotation, heading=heading)
        self._target = (target_rotation, self._resolve_position_target_b(position))

    def _resolve_relative_tool_rotation(self, current_rot_b: agx.Quat, delta: agx.Vec3, *, heading: float) -> agx.Quat:
        return resolve_relative_tool_rotation(current_rot_b, delta, self.cfg.tilt_frame, heading)

    def apply_actions(self) -> None:
        q = self._get_current_q()
        candidate = self._ik_method.compute_joint_targets(q_current=q, target=self._target)
        self._record_ik_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map_position(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class TaskSpaceLinearVelocityAction(TaskSpaceAction[agx_math.AgxTwist]):
    """Command base-frame linear velocity [vx, vy, vz].

    constrain_orientation adds a zero angular velocity objective, without
    correcting orientation drift. Otherwise rotation is unconstrained.
    """

    cfg: actions_cfg.TaskSpaceLinearVelocityActionCfg
    ACTION_DIM = 3
    IK_OBJECTIVE = LINEAR_VELOCITY

    @classmethod
    def select_ik_objective(cls, constrain_orientation: bool) -> IKObjective[agx_math.AgxTwist]:
        return TWIST if constrain_orientation else cls.IK_OBJECTIVE

    @property
    def ik_objective(self) -> IKObjective[agx_math.AgxTwist]:
        return self.select_ik_objective(self.cfg.constrain_orientation)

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
            name: self._joints[name].affine.map_velocity(value)
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)


class TaskSpaceTwistAction(TaskSpaceAction[agx_math.AgxTwist]):
    """Command end-effector twist [vx, vy, vz, wx, wy, wz]."""

    cfg: actions_cfg.TaskSpaceTwistActionCfg
    ACTION_DIM = 6
    IK_OBJECTIVE = TWIST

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
            name: self._joints[name].affine.map_velocity(value)
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)
