# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

from typing import TYPE_CHECKING

from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class modify_reward_weight(ManagerTermBase):
    """Curriculum that modifies the reward weight based on step-wise schedule - IsaacLab style."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Get term configuration
        term_name = cfg.params["term_name"]
        self._term_cfg = None
        
        # Find the reward term
        for i, name in enumerate(env.reward_manager._term_names):
            if name == term_name:
                self._term_cfg = env.reward_manager._term_cfgs[i]
                break

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> float:
        # Get parameters from config
        weight = self.cfg.params["weight"]
        num_steps = self.cfg.params["num_steps"]
        
        # Update term settings after num_steps (use parameters from config)
        if env.total_step_count > num_steps:
            if self._term_cfg is not None:
                self._term_cfg.weight = weight

        return self._term_cfg.weight if self._term_cfg else 0.0

    def reset(self):
        """Reset curriculum state."""
        pass
