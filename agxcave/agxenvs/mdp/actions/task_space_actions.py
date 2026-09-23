from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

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

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        torch.mul(self._raw_actions, self._scale, out=self._processed_actions)
        self._action_was_accepted = ActionAcceptance.NOT_EVALUATED

    def get_current_pose_b(self) -> agx_math.AgxPose:
        """Get current pose in the kinematics chain base frame."""

        q = self._get_current_q()
        pose = self._chain.compute_FK_b(q=q)
        return pose

    def _resolve_joint_names(self) -> tuple[str, ...]:
        prefix = f"{self._asset.model_name}."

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

    def _compute_IK(self, q_current, p_target, rot_target):
        method = self.cfg.method
        if method == "ik":
            candidate = self._chain.compute_IK_b(q_current=q_current, p_target=p_target, rot_target=rot_target)
        elif method == "differential_ik":
            candidate = compute_diff_IK  # Find manipulator jacobian. Do psuedo inverse.

    def _record_IK_result(self, candidate: list[float] | None) -> None:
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

    The current end-effector orientation is held fixed when solving the inverse kinematics.
    Absolute commands target a position in the chain base frame. Relative
    commands add a position delta to the current target.
    """

    cfg: actions_cfg.TaskSpacePositionActionCfg
    ACTION_DIM = 3

    def apply_actions(self) -> None:
        q = self._get_current_q()
        ee_rot_current, ee_pos_current = self._chain.compute_FK_b(q=q)
        position_target = self._resolve_position_target_b(ee_pos_current)

        method = self.cfg.method
        if method == "ik":
            candidate = self._chain.compute_IK_b(q_current=q, p_target=position_target, rot_target=ee_rot_current)
        elif method == "differential_ik":
            candidate = self._chain.compute_differential_IK_b(
                q_current=q,
                p_current=ee_pos_current,
                rot_current=ee_rot_current,
                p_target=position_target,
                rot_target=ee_rot_current,
                differential_ik_cfg=self.cfg.differential_ik,
            )
        else:
            raise NotImplementedError
        self._record_IK_result(candidate)
        new = candidate if candidate is not None else q
        joint_action = {jname: self._joints[jname].affine.map(v) for jname, v in zip(self._joints, new, strict=True)}
        self._asset.set_joint_position_target(joint_action)


class TaskSpacePoseAction(TaskSpaceAction):
    """Command end-effector pose.

    Absolute commands target a pose in the chain base frame. Relative commands
    apply a delta pose to the current pose.
    """

    cfg: actions_cfg.TaskSpacePoseActionCfg
    ACTION_DIM = 6

    def apply_actions(self) -> None:
        q = self._get_current_q()
        ee_quat_current, ee_pos_current = self._chain.compute_FK_b(q=q)
        position_target = self._resolve_position_target_b(ee_pos_current)
        rot_target = self._resolve_rotation_target_b(ee_quat_current)
        method = self.cfg.method
        if method == "ik":
            candidate = self._chain.compute_IK_b(q_current=q, p_target=position_target, rot_target=rot_target)
        elif method == "differential_ik":
            candidate = self._chain.compute_differential_IK_b(
                q_current=q,
                p_current=ee_pos_current,
                rot_current=ee_quat_current,
                p_target=position_target,
                rot_target=rot_target,
                differential_ik_cfg=self.cfg.differential_ik,
            )
        else:
            raise NotImplementedError
        self._record_IK_result(candidate)
        new = candidate if candidate is not None else q
        joint_action = {jname: self._joints[jname].affine.map(v) for jname, v in zip(self._joints, new, strict=True)}
        self._asset.set_joint_position_target(joint_action)
