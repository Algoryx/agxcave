from __future__ import annotations

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, Sequence

import agx
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionAcceptance, ActionTerm
from agxcave.agxenvs.utils import agx_math

from .ik_methods import BaseIKMethod, DifferentialIKMethod, PositionIKMethod

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

    from . import actions_cfg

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
    _ik_method: BaseIKMethod
    """IK solver whose explicit solve method is selected by the action."""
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
        self._ik_method = cfg.method.class_type(cfg.method, self._chain)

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
        return [joint.affine.inv_map_position(joint.position) for joint in self._joints.values()]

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


class TaskSpacePositionAction(TaskSpaceAction[agx.Vec3]):
    """Command end-effector position in the chain base frame.

    Relative commands add a delta to the position measured when processed.
    When constrain_orientation is True, both modes hold orientation measured
    at that time through the inner physics steps. Otherwise rotation is free.
    """

    cfg: actions_cfg.TaskSpacePositionActionCfg
    ACTION_DIM = 3

    _ik_method: DifferentialIKMethod | PositionIKMethod

    @property
    def initial_target(self) -> agx.Vec3:
        rotation, position = self._chain.compute_FK_b(q=self._get_current_q())
        self._orientation_target = agx.Quat(*rotation)
        return agx.Vec3(position)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        rotation, position = self._chain.compute_FK_b(q=self._get_current_q())
        self._orientation_target = agx.Quat(*rotation)
        self._target = self._resolve_position_target_b(position)

    def apply_actions(self) -> None:
        q = self._get_current_q()
        if self.cfg.constrain_orientation:
            candidate = self._ik_method.solve_pose(q_current=q, pose=(self._orientation_target, self._target))
        elif isinstance(self._ik_method, DifferentialIKMethod):
            candidate = self._ik_method.solve_position(q_current=q, position=self._target)
        else:
            raise ValueError("PositionIKMethodCfg requires constrain_orientation=True.")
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

    _ik_method: DifferentialIKMethod | PositionIKMethod

    @property
    def initial_target(self) -> agx_math.AgxPose:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        rotation, position = self._chain.compute_FK_b(q=self._get_current_q())
        self._target = (self._resolve_rotation_target_b(rotation), self._resolve_position_target_b(position))

    def apply_actions(self) -> None:
        q = self._get_current_q()
        candidate = self._ik_method.solve_pose(q_current=q, pose=self._target)
        self._record_ik_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map_position(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class TaskSpaceLinearVelocityAction(TaskSpaceAction[agx.Vec3]):
    """Command base-frame linear velocity [vx, vy, vz].

    constrain_orientation adds a zero angular velocity objective, without
    correcting orientation drift. Otherwise rotation is unconstrained.
    """

    cfg: actions_cfg.TaskSpaceLinearVelocityActionCfg
    ACTION_DIM = 3

    _ik_method: DifferentialIKMethod

    @property
    def initial_target(self) -> agx.Vec3:
        return agx.Vec3()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._target = agx.Vec3(*self._processed_actions.tolist())

    def apply_actions(self) -> None:
        q = self._get_current_q()

        if self.cfg.constrain_orientation:
            candidate = self._ik_method.solve_twist(q_current=q, twist=(self._target, agx.Vec3()))
        else:
            candidate = self._ik_method.solve_linear_velocity(q_current=q, linear_velocity=self._target)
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

    _ik_method: DifferentialIKMethod

    @property
    def initial_target(self) -> agx_math.AgxTwist:
        return agx.Vec3(), agx.Vec3()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        command = self._processed_actions.tolist()
        self._target = (agx.Vec3(*command[:3]), agx.Vec3(*command[3:]))

    def apply_actions(self) -> None:
        q = self._get_current_q()

        candidate = self._ik_method.solve_twist(q_current=q, twist=self._target)
        self._record_ik_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map_velocity(value)
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)
