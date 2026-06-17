from __future__ import annotations

from typing import TYPE_CHECKING
import torch
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionTerm

if TYPE_CHECKING:
    from . import actions_cfg
    from agxcave.agxenvs import ManagerBasedEnv


class BinaryJointAction(ActionTerm):
    cfg: actions_cfg.BinaryJointActionCfg
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _clip: torch.Tensor
    """The clip applied to the processed action."""

    def __init__(self, cfg: actions_cfg.BinaryJointActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        asset_joints = self._asset.joint_interface.joints

        # Always build a new dict, in the desired order
        joint_names = tuple(cfg.joint_names or asset_joints.keys())
        self._joints = {jname: asset_joints[jname] for jname in joint_names}
        self._num_joints = len(self._joints)
        self._joint_names = joint_names

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self.raw_actions)

        self._open_command = torch.tensor(
            [cfg.open_command[key] for key in joint_names],
            device=self.device,
        )
        self._close_command = torch.tensor(
            [cfg.close_command[key] for key in joint_names],
            device=self.device,
        )

        # parse clip
        if cfg.clip is not None:
            default = (-float("inf"), float("inf"))
            clip_vals = [cfg.clip.get(name, default) for name in self._joints.keys()]
            self._clip = torch.tensor(clip_vals, device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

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
    def action_names(self) -> tuple[str, ...] | None:
        if self.action_dim == len(self._joint_names):
            return self._joint_names
        return None

    def process_actions(self, actions: torch.Tensor) -> None:
        actions = actions.flatten()
        self._raw_actions[:] = actions
        if actions.dtype == torch.bool:
            close_mask = ~actions
        else:
            close_mask = actions < 0

        self._processed_actions = torch.where(
            close_mask,
            self._close_command,
            self._open_command,
        )
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, 0],
                max=self._clip[:, 1],
            )


class BinaryJointPositionAction(BinaryJointAction):
    """Binary joint action that sets the binary action into joint position targets."""

    cfg: actions_cfg.BinaryJointPositionActionCfg
    """The configuration of the action term."""

    def apply_actions(self):
        joint_action = {jname: float(val) for jname, val in zip(self._joints, self._processed_actions)}
        self._asset.set_joint_position_target(joint_action)


class BinaryJointVelocityAction(BinaryJointAction):
    """Binary joint action that sets the binary action into joint velocity targets."""

    cfg: actions_cfg.BinaryJointVelocityActionCfg

    def apply_actions(self):
        joint_action = {jname: float(val) for jname, val in zip(self._joints, self._processed_actions)}
        self._asset.set_joint_velocity_target(joint_action)


class BinaryJointEffortAction(BinaryJointAction):
    """Binary joint action that sets the binary action into joint effort targets."""

    cfg: actions_cfg.BinaryJointEffortActionCfg

    def apply_actions(self):
        joint_action = {jname: float(val) for jname, val in zip(self._joints, self._processed_actions)}
        self._asset.set_joint_effort_target(joint_action)
