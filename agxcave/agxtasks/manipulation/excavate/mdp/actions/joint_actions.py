# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

from typing import TYPE_CHECKING
import torch

from agxcave.agxenvs.managers import ActionTerm
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from .actions_cfg import (
        JointActionCfg, JointVelocityActionCfg
    )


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
        self.handles = [self.robot.signals.inputs[n] for n in cfg.signal_names]
        self._num_joints: int = len(cfg.signal_names)
        # buffers
        self.raw  = torch.zeros(self.action_dim, device=self.device)
        self.proc = torch.zeros_like(self.raw)

        # broadcast scale / offset to 1-D
        self.scale  = self._to_tensor(cfg.scale)
        self.offset = self._to_tensor(cfg.offset)

        if cfg.clip:
            lo = torch.tensor([cfg.clip[n][0] for n in cfg.signal_names], device=self.device)
            hi = torch.tensor([cfg.clip[n][1] for n in cfg.signal_names], device=self.device)
            self.clip_lo, self.clip_hi = lo, hi
        else:
            self.clip_lo = self.clip_hi = None

    # ------------------------------------------------------------------ #
    def _to_tensor(self, item):
        if isinstance(item, dict):
            vals = [item[n] for n in self.cfg.signal_names]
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

    # def __init__(self, cfg, env):
    #     super().__init__(cfg, env)

    def apply_actions(self):
        for h, v in zip(self.handles, self.proc.tolist()):
            # print(h, v)
            # print("act value", v)
            pass