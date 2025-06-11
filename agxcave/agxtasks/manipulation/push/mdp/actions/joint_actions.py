# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from agxcave.agxenvs.managers import ActionTerm

if TYPE_CHECKING:
    from .actions_cfg import (
        JointActionCfg, JointVelocityActionCfg, JointTorqueActionCfg
    )

from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

# ------------------------------------------------------------------ #
#  base helper
# ------------------------------------------------------------------ #
class JointActionTerm(ActionTerm):
    cfg: JointActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        # hinges / bodies resolved via env.getObject(...)
        robot_cfg = SceneEntityCfg(cfg.asset_name)
        self.robot = env.scene.assets[robot_cfg.name]
        self.handles = [self.robot.joints[n] for n in cfg.joint_names]
        self._num_joints: int = len(cfg.joint_names)
        # buffers
        self.raw  = torch.zeros(self.action_dim, device=self.device)
        self.proc = torch.zeros_like(self.raw)

        # broadcast scale / offset to 1-D
        self.scale  = self._to_tensor(cfg.scale)
        self.offset = self._to_tensor(cfg.offset)

        if cfg.clip:
            lo = torch.tensor([cfg.clip[n][0] for n in cfg.joint_names], device=self.device)
            hi = torch.tensor([cfg.clip[n][1] for n in cfg.joint_names], device=self.device)
            self.clip_lo, self.clip_hi = lo, hi
        else:
            self.clip_lo = self.clip_hi = None

    # ------------------------------------------------------------------ #
    def _to_tensor(self, item):
        if isinstance(item, dict):
            vals = [item[n] for n in self.cfg.joint_names]
            return torch.tensor(vals, device=self.device)
        else:
            return torch.tensor(item, device=self.device).expand(self.action_dim)

    def process_actions(self, a: torch.Tensor):
        self.raw.copy_(a)
        self.proc.copy_(self.raw * self.scale + self.offset)
        if self.clip_lo is not None:
            torch.clamp(self.proc, self.clip_lo, self.clip_hi, out=self.proc)

    def apply_actions(self):
        raise NotImplementedError
    
        """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return self._num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions


# ------------------------------------------------------------------ #
#  velocity implementation
# ------------------------------------------------------------------ #
class JointVelocityAction(JointActionTerm):
    cfg: JointVelocityActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.use_default_offset:
            cur = [h.getMotor1D().getCurrentSpeed() for h in self.handles]
            self.offset.copy_(torch.tensor(cur, device=self.device))

    def apply_actions(self):
        for h, v in zip(self.handles, self.proc.tolist()):
            motor = h.getMotor1D()
            motor.setLockedAtZeroSpeed(False)  # always unlock before setSpeed
            motor.setSpeed(v)

# ------------------------------------------------------------------ #
#  torque implementation
# ------------------------------------------------------------------ #
class JointTorqueActionTerm(JointActionTerm):
    cfg: JointTorqueActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_tau = torch.tensor(cfg.max_torque, device=self.device)

    def process_actions(self, a: torch.Tensor):
        # raw action ∈ [-1,1] → torque
        self.proc.copy_(a.clamp(-1.0, 1.0) * self.max_tau)

    def apply_actions(self):
        # ActuatedRobot already has a helper
        self.env.scene.assets["robot"].apply_torques(self.proc.tolist())
