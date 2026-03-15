# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

import numpy as np
from collections import deque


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


class DifficultyCurriculum(ManagerTermBase):
    """ Curriculum which increments a difficulty based on success or not

    Looks for 'termination_reason' in env.extras, and keeps a rolling list
    of the last 'maxlen' success/fail, coded as 1/0.

    Increments env.difficulty positivly/negativly if
    1. the list is full
    2. mean is more/less than upgrade/downgrade level
    while we also make sure it is in the range [0, 1]

    The difficulty parameter can then be accessed from env.difficulty,
    for e.g. rewards or other terms.

    Alternativly, it can be accessed through
    env.extras['log']['Curriculum/<curriculum-name>/difficulty']
    where <curriculum-name> is the name of the CurriculumTermCfg instance
    in the CurriculumCfg.
    """
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Get any already set difficulty, or use 0 by default.
        env.difficulty = cfg.params.get("difficulty", 0.0)
        # Get other parameters
        self.downgrade_level = cfg.params.get("downgrade_level", 0.3)
        self.upgrade_level = cfg.params.get("upgrade_level", 0.7)
        maxlen = cfg.params.get("maxlen", 10)
        self.increment = cfg.params.get("increment", 1/100.0)
        # Make instance of list
        self.success_list = deque(maxlen=maxlen)

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update difficulty based on success rate."""

        if 'termination_reason' in env.extras:
            termination_reason = env.extras['termination_reason']
            termination_int = 1 if termination_reason == 'success' else 0
            self.success_list.append(termination_int)

        is_full = (len(self.success_list) == self.success_list.maxlen)
        mean = float(np.mean(self.success_list)) if self.success_list else 0.0

        # Increase or decrease difficulty
        if is_full and mean > self.upgrade_level:
            env.difficulty += self.increment
            self.success_list.clear()
            if env.difficulty > 0:
                print(f"## downgrade difficulty:{env.difficulty}")

        if is_full and mean < self.downgrade_level:
            env.difficulty -= self.increment
            self.success_list.clear()
            if env.difficulty < 1:
                print(f"## upgrade difficulty:{env.difficulty}")

        # Make sure difficulty is in [0, 1]
        env.difficulty = np.clip(env.difficulty, 0, 1)

        return {"difficulty": env.difficulty}

    def reset(self):
        """Reset curriculum state."""
        pass  # TODO: OK?
