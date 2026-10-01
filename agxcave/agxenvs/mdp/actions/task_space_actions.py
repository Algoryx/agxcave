from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar, Sequence

import agx
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionAcceptance, ActionTerm
from agxcave.agxenvs.utils import agx_math

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

    from . import actions_cfg

logger = logging.getLogger(__name__)


class TaskSpaceAction(ActionTerm):
    """Base class for task-space actions driven by a kinematic chain."""

    cfg: actions_cfg.TaskSpaceActionCfg
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _scale: torch.Tensor
    """The scaling factor applied to the input action."""
    ACTION_DIM: ClassVar[int]

    def __init__(self, cfg: actions_cfg.TaskSpaceActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        asset_joints = self._asset.joint_interface.joints

        self._chain = self._asset.kinematic_chains[cfg.chain_name]
        self._joint_names = self._resolve_joint_names()
        self._joints = {jname: asset_joints[jname] for jname in self._joint_names}
        self._num_joints = len(self._joints)
        self._use_relative_targets = self.cfg.use_relative_targets
        self._ik_method = self.cfg.method.class_type(self.cfg.method, self._chain)

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self.raw_actions)
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED
        self._relative_target_pose: agx_math.AgxPose | None = None

        if isinstance(cfg.scale, (float, int)):
            self._scale = torch.full((self.action_dim,), float(cfg.scale), device=self.device)
        else:
            if len(cfg.scale) != self.action_dim:
                raise ValueError(f"Task-space scale must have length {self.action_dim}, got {len(cfg.scale)}.")
            self._scale = torch.tensor(cfg.scale, device=self.device)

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
        self._relative_target_pose = None

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        torch.mul(self._raw_actions, self._scale, out=self._processed_actions)
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED

    def _cache_relative_target_pose(self) -> None:
        if self._use_relative_targets:
            rotation, position = self.get_current_pose_b()
            target_position = self._resolve_position_target_b(position)
            target_rotation = self._resolve_rotation_target_b(rotation) if self.cfg.command_type == "pose" else rotation
            self._relative_target_pose = (agx.Quat(*target_rotation), agx.Vec3(*target_position))

    def _get_target_pose_b(self, q: Sequence[float]) -> agx_math.AgxPose | None:
        if self._use_relative_targets:
            return self._relative_target_pose
        rotation, position = self._chain.compute_FK_b(q=q)
        target_rotation = self._resolve_rotation_target_b(rotation) if self.cfg.command_type == "pose" else rotation
        return target_rotation, self._resolve_position_target_b(position)

    def get_current_pose_b(self) -> agx_math.AgxPose:
        """Get current pose in the kinematics chain base frame."""

        q = self._get_current_q()
        pose = self._chain.compute_FK_b(q=q)
        return pose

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

    def _record_IK_result(self, candidate: Sequence[float] | None) -> None:
        if candidate is None:
            self._action_was_accepted = ActionAcceptance.REJECTED
            logger.debug(
                "Action %s was rejected because no valid inverse kinematics solution was found.",
                self._raw_actions,
            )
        elif self._action_was_accepted == ActionAcceptance.NOT_EVALUATED:
            self._action_was_accepted = ActionAcceptance.ACCEPTED


class TaskSpacePositionAction(TaskSpaceAction):
    """Command end-effector position.

    Absolute commands target a position in the chain base frame and retain the
    measured orientation. Relative commands resolve position and orientation
    once when processed, then hold that pose through the inner physics steps.
    """

    cfg: actions_cfg.TaskSpacePositionActionCfg
    ACTION_DIM = 3

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._cache_relative_target_pose()

    def apply_actions(self) -> None:
        q = self._get_current_q()
        target_pose = self._get_target_pose_b(q)
        candidate = (
            None if target_pose is None else self._ik_method.compute_joint_targets(q_current=q, target=target_pose)
        )
        if target_pose is not None:
            self._record_IK_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class TaskSpacePoseAction(TaskSpaceAction):
    """Command end-effector pose.

    Absolute commands target a pose in the chain base frame. Relative commands
    apply a delta to the pose measured when processed, then hold that target
    through the inner physics steps. Each new action references the latest pose.
    """

    cfg: actions_cfg.TaskSpacePoseActionCfg
    ACTION_DIM = 6

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._cache_relative_target_pose()

    def apply_actions(self) -> None:
        q = self._get_current_q()
        target_pose = self._get_target_pose_b(q)
        candidate = (
            None if target_pose is None else self._ik_method.compute_joint_targets(q_current=q, target=target_pose)
        )
        if target_pose is not None:
            self._record_IK_result(candidate)

        new_q = q if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value) for name, value in zip(self._joints, new_q, strict=True)
        }
        self._asset.set_joint_position_target(joint_action)


class TaskSpaceLinearVelocityAction(TaskSpaceAction):
    """Command end-effector linear velocity [vx, vy, vz]."""

    cfg: actions_cfg.TaskSpaceLinearVelocityActionCfg
    ACTION_DIM = 3

    def apply_actions(self) -> None:
        q = self._get_current_q()

        target_linear_vel = self._processed_actions.tolist()
        target_twist = (agx.Vec3(*target_linear_vel), agx.Vec3())

        candidate = self._ik_method.compute_joint_targets(q_current=q, target=target_twist)
        self._record_IK_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value)
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)


class TaskSpaceTwistAction(TaskSpaceAction):
    """Command end-effector twist [vx, vy, vz, wx, wy, wz]."""

    cfg: actions_cfg.TaskSpaceTwistActionCfg
    ACTION_DIM = 6

    def apply_actions(self) -> None:
        q = self._get_current_q()

        target = self._processed_actions.tolist()
        target_twist = (agx.Vec3(*target[:3]), agx.Vec3(*target[3:]))

        candidate = self._ik_method.compute_joint_targets(q_current=q, target=target_twist)
        self._record_IK_result(candidate)

        joint_velocities = [0.0] * self._num_joints if candidate is None else candidate
        joint_action = {
            name: self._joints[name].affine.map(value)
            for name, value in zip(self._joints, joint_velocities, strict=True)
        }
        self._asset.set_joint_velocity_target(joint_action)
