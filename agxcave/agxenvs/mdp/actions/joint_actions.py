from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionTerm

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

    from . import actions_cfg


class JointAction(ActionTerm):
    cfg: actions_cfg.JointActionCfg
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _scale: torch.Tensor | float
    """The scaling factor applied to the input action."""
    _offset: torch.Tensor | float
    """The offset applied to the input action."""
    _clip: torch.Tensor
    """The clip applied to the input action."""

    def __init__(self, cfg: actions_cfg.JointActionCfg, env: ManagerBasedEnv) -> None:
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

        # parse scale
        if isinstance(cfg.scale, (float, int)):
            self._scale = float(cfg.scale)
        elif isinstance(cfg.scale, dict):
            scale_vals = [float(cfg.scale.get(name, 1)) for name in self._joints.keys()]
            self._scale = torch.tensor(scale_vals, device=self.device)
        else:
            raise ValueError(f"Unsupported scale type: {type(cfg.scale)} among float and dict.")

        # parse offset
        if isinstance(cfg.offset, (float, int)):
            self._offset = float(cfg.offset)
        elif isinstance(cfg.offset, dict):
            offset_vals = [float(cfg.offset.get(name, 0)) for name in self._joints.keys()]
            self._offset = torch.tensor(offset_vals, device=self.device)
        else:
            raise ValueError(f"Unsupported offset type: {type(cfg.offset)} among float and dict.")

        # parse clip
        if cfg.clip is not None:
            default = (-float("inf"), float("inf"))
            clip_vals = [cfg.clip.get(name, default) for name in self._joints.keys()]
            self._clip = torch.tensor(clip_vals, device=self.device)

    @property
    def action_dim(self) -> int:
        return self._num_joints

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
    def action_names(self) -> tuple[str, ...]:
        return self._joint_names

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._processed_actions = self._raw_actions * self._scale + self._offset
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(self._processed_actions, min=self._clip[:, 0], max=self._clip[:, 1])


class JointPositionAction(JointAction):
    """
    Joint action term that applies the processed actions to the articulation's joints as position
    commands.
    """

    cfg: actions_cfg.JointPositionActionCfg
    """The configuration of the action term."""

    def apply_actions(self):
        joint_action = {jname: float(val) for jname, val in zip(self._joints, self._processed_actions)}
        # set joint velocity targets
        self._asset.set_joint_position_target(joint_action)


class JointVelocityAction(JointAction):
    """
    Joint action term that applies the processed actions to the articulation's joints as velocity
    commands.
    """

    cfg: actions_cfg.JointVelocityActionCfg
    """The configuration of the action term."""

    def apply_actions(self):
        joint_action = {jname: float(val) for jname, val in zip(self._joints, self._processed_actions)}
        # set joint velocity targets
        self._asset.set_joint_velocity_target(joint_action)


class JointEffortAction(JointAction):
    """
    Joint action term that applies the processed actions to the articulation's joints as effort
    commands.
    """

    cfg: actions_cfg.JointVelocityActionCfg
    """The configuration of the action term."""

    def apply_actions(self):
        joint_action = {jname: float(val) for jname, val in zip(self._joints, self._processed_actions)}
        # set joint effort targets
        self._asset.set_joint_effort_target(joint_action)
