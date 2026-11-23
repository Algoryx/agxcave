from __future__ import annotations

import torch
from prettytable import PrettyTable
from collections.abc import Sequence
from typing import TYPE_CHECKING

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import RewardTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class RewardManager(ManagerBase):
    """Manager for computing reward signals in a single-env AGX world."""

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        # parse term configs
        self._term_names = []
        self._term_cfgs = []
        self._class_term_cfgs = []
        super().__init__(cfg, env)
        # episodic sums and step rewards (scalar)
        self._episode_sums = {name: 0.0 for name in self._term_names}
        self._reward_buf = 0.0
        self._step_reward = {name: 0.0 for name in self._term_names}

    def __str__(self) -> str:
        msg = f"<RewardManager> contains {len(self._term_names)} active terms.\n"
        table = PrettyTable()
        table.title = "Active Reward Terms"
        table.field_names = ["Index", "Name", "Weight"]
        table.align["Name"] = "l"
        table.align["Weight"] = "r"
        for idx, (name, cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            table.add_row([idx, name, cfg.weight])
        return msg + table.get_string() + "\n"

    @property
    def active_terms(self) -> list[str]:
        return self._term_names

    def reset(self) -> dict[str, float]:
        """Reset the reward manager, returning episode sums."""
        extras = self._get_reset_metrics()
        for name in self._episode_sums:
            self._episode_sums[name] = 0.0
        # reset any stateful term objects
        for term_cfg in self._class_term_cfgs:
            if hasattr(term_cfg.func, "reset"):
                term_cfg.func.reset()
        return extras

    def get_step_metrics(self) -> dict[str, float]:
        """Return the last weighted reward rates before multiplication by dt."""
        return {f"Step_Reward/{name}": value for name, value in self._step_reward.items()}

    def _get_reset_metrics(self) -> dict[str, float]:
        """Snapshot time-integrated episode reward sums before they are cleared."""
        return {f"Episode_Reward/{name}": total for name, total in self._episode_sums.items()}

    def compute(self, dt) -> float:
        # def compute(self) -> float:
        # dt from env
        dt = dt  # self._env.physics_dt
        self._reward_buf = 0.0
        # compute each term
        for name, cfg in zip(self._term_names, self._term_cfgs):
            if cfg.weight == 0.0:
                continue
            value = cfg.func(self._env, **cfg.params)
            # assume scalar or tensor of shape (1,)
            if isinstance(value, torch.Tensor):
                value = float(value.item())
            r = value * cfg.weight * dt
            self._reward_buf += r
            self._episode_sums[name] += r
            self._step_reward[name] = r / dt if dt != 0 else 0.0
        return self._reward_buf

    def get_active_iterable_terms(self) -> Sequence[tuple[str, list[float]]]:
        # env_idx ignored in single-env
        return [(name, [self._step_reward[name]]) for name in self._term_names]

    def set_term_cfg(self, term_name: str, cfg: RewardTermCfg):
        if term_name not in self._term_names:
            raise ValueError(f"Reward term '{term_name}' not found.")
        self._term_cfgs[self._term_names.index(term_name)] = cfg

    def get_term_cfg(self, term_name: str) -> RewardTermCfg:
        if term_name not in self._term_names:
            raise ValueError(f"Reward term '{term_name}' not found.")
        return self._term_cfgs[self._term_names.index(term_name)]

    def _prepare_terms(self):
        # 1. collect attributes from class and instance
        cfg_items = {k: v for k, v in vars(self.cfg.__class__).items() if not k.startswith("__")}
        cfg_items.update(self.cfg.__dict__)  # instance overrides class

        # 2. iterate over all terms
        for name, term_cfg in cfg_items.items():
            if term_cfg is None or callable(term_cfg):
                continue
            if not isinstance(term_cfg, RewardTermCfg):
                raise TypeError(f"Config for term '{name}' is not RewardTermCfg.")
            if not isinstance(term_cfg.weight, (float, int)):
                raise TypeError(f"Weight for term '{name}' must be float or int.")
            self._resolve_common_term_cfg(name, term_cfg)
            self._term_names.append(name)
            self._term_cfgs.append(term_cfg)
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
