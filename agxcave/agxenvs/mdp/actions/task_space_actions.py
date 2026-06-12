from __future__ import annotations

from typing import TYPE_CHECKING
import torch

from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets import KinematicChain

if TYPE_CHECKING:
    from . import actions_cfg
    from agxcave.agxenvs import ManagerBasedEnv


class TaskSpaceAction(ActionTerm):
    """Base class for task-space actions driven by a kinematic chain."""

    cfg: actions_cfg.TaskSpaceActionCfg
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _scale: torch.Tensor
    """The scaling factor applied to the input action."""

    def __init__(self, cfg: actions_cfg.TaskSpaceActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        if cfg.method != "ik":
            raise NotImplementedError(f"Task-space action method {cfg.method!r} is not implemented yet.")

        asset_joints = self._asset.joint_interface.joints

        self._chain = self._get_chain(self._asset)
        self._joint_names = self._resolve_joint_names()
        self._joints = {jname: asset_joints[jname] for jname in self._joint_names}
        self._num_joints = len(self._joints)

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self.raw_actions)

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

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._processed_actions = self._raw_actions * self._scale

    def _resolve_joint_names(self) -> tuple[str, ...]:
        controllable_joints = self._chain.controllable_joints
        joint_names = tuple(
            joint.getName().removeprefix(f"{self._asset.cfg.model_name}.") for joint in controllable_joints
        )
        missing = [name for name in joint_names if name not in self._asset.joint_interface.joints]
        if missing:
            raise RuntimeError(f"Kinematic chain joints not found in joint interface: {missing}.")
        return joint_names

    def _get_current_q(self) -> list[float]:
        return [joint.affine.inv_map(joint.position) for joint in self._joints.values()]

    def _get_end_effector_pose_fk_b(self) -> tuple[list[float], list[float]]:
        return self._chain.compute_FK_b(q=self._get_current_q())

    def _get_end_effector_pose_fk_w(self) -> tuple[list[float], list[float]]:
        return self._chain.compute_FK_w(q=self._get_current_q())

    def _resolve_position_target_b(self, current_pos_b: list[float]) -> list[float]:
        command = self._processed_actions.tolist()
        if self.cfg.relative_mode:
            return [current + delta for current, delta in zip(current_pos_b, command, strict=True)]
        return command

    @staticmethod
    def _get_chain(asset) -> KinematicChain:
        chain = asset.kinematic_chain
        if chain is None:
            raise RuntimeError("Cannot create task-space action without kinematic chain.")
        return chain


class TaskSpacePositionAction(TaskSpaceAction):
    """Command end-effector position in the chain base frame.

    The current end-effector orientation is held fixed during IK.
    """

    cfg: actions_cfg.TaskSpacePositionActionCfg

    @property
    def action_dim(self) -> int:
        return 3

    def apply_actions(self) -> None:
        q = self._get_current_q()
        ee_rot_current, ee_pos_current = self._get_end_effector_pose_fk_b()
        position_target = self._resolve_position_target_b(ee_pos_current)
        candidate = self._chain.compute_IK_b(q_current=q, p_target=position_target, rot_target=ee_rot_current)
        new = candidate if candidate is not None else q
        joint_action = {jname: self._joints[jname].affine.map(v) for jname, v in zip(self._joints, new, strict=True)}
        self._asset.set_joint_position_target(joint_action)


class TaskSpacePoseAction(TaskSpaceAction):
    cfg: actions_cfg.TaskSpacePoseActionCfg

    @property
    def action_dim(self) -> int:
        return 6

    def apply_actions(self) -> None:
        raise NotImplementedError("TaskSpacePoseAction is not implemented yet.")
