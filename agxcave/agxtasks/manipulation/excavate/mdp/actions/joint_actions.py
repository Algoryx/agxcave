# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

from typing import TYPE_CHECKING
import torch

from agxcave.agxenvs.managers import ActionTerm
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from .actions_cfg import JointActionCfg


# ------------------------------------------------------------------ #
#  base helper
# ------------------------------------------------------------------ #
class JointActionTerm(ActionTerm):
    cfg: JointActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        robot_cfg = SceneEntityCfg(cfg.asset_name)
        self.robot = env.scene.assets[robot_cfg.name]
        self._num_joints = 1
        # buffers
        self.raw = torch.zeros(self.action_dim, device=self.device)
        self.proc = torch.zeros_like(self.raw)

    # ------------------------------------------------------------------ #
    def _to_tensor(self, item):
        return torch.tensor(item, device=self.device).expand(self.action_dim)

    def process_actions(self, action: torch.Tensor):
        self.raw.copy_(action)
        self.proc.copy_(self.raw * self.cfg.scale + self.cfg.offset)
        if self.cfg.clip is not None:
            torch.clamp(self.proc, self.cfg.clip[0], self.cfg.clip[1], out=self.proc)

    def apply_actions(self):
        self.cfg.control_signal(self.robot, self.proc.item())

    @property
    def action_dim(self) -> int:
        return self._num_joints
