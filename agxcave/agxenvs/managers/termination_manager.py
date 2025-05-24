from __future__ import annotations

import torch
from collections.abc import Sequence
from prettytable import PrettyTable

from typing import TYPE_CHECKING

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase

if TYPE_CHECKING:
    from agxcave.agxenvs.managers.manager_term_cfg import RewardTermCfg


class TerminationManager(ManagerBase):
    """Aggregates multiple TerminationTermCfg into Gym-style terminated/truncated signals."""
    def __init__(self, cfg: object, env: ManagerBasedEnv):
        # parse terms (names + cfgs)
        self._term_names: list[str] = []
        self._term_cfgs:  list[TerminationTermCfg] = []
        self._class_term_cfgs: list[TerminationTermCfg] = []
        super().__init__(cfg, env)

        # buffers for each term
        self._term_dones = {
            name: torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            for name in self._term_names
        }
        # aggregated
        self._truncated_buf  = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._terminated_buf = torch.zeros_like(self._truncated_buf)

    def __str__(self) -> str:
        msg = f"<TerminationManager> with {len(self._term_names)} terms\n"
        table = PrettyTable(["Idx","Name","TimeOut"])
        for i, name in enumerate(self._term_names):
            table.add_row([i, name, self._term_cfgs[i].time_out])
        return msg + table.get_string()

    @property
    def active_terms(self) -> list[str]:
        return self._term_names

    @property
    def dones(self) -> torch.Tensor:
        """Union of terminated & truncated."""
        return self._terminated_buf | self._truncated_buf

    @property
    def terminated(self) -> torch.Tensor:
        return self._terminated_buf

    @property
    def time_outs(self) -> torch.Tensor:
        return self._truncated_buf

    def reset(self) -> dict[str,int]:
        extras: dict[str, int] = {}
        for name, buf in self._term_dones.items():
            count = int(buf.item())   # boolean stored as 0 or 1
            extras[f"Episode_Termination/{name}"] = count
            self._term_dones[name].zero_()
        # reset any stateful term objects
        for term_cfg in self._class_term_cfgs:
            if hasattr(term_cfg.func, "reset"):
                term_cfg.func.reset()
        return extras

    def compute(self) -> torch.Tensor:
        """Compute all term signals, fill buffers, and return union."""
        # clear
        self._truncated_buf[:] = False
        self._terminated_buf[:] = False

        for name, cfg in zip(self._term_names, self._term_cfgs):
            val = cfg.func(self._env, **cfg.params)
            if cfg.time_out:
                self._truncated_buf |= val
            else:
                self._terminated_buf |= val
            self._term_dones[name][:] = val

        return self._terminated_buf | self._truncated_buf

    def get_term(self, name: str) -> torch.Tensor:
        return self._term_dones[name]

    def get_active_iterable_terms(self, env_idx: int):
        return [(name, [self._term_dones[name][env_idx].item()]) for name in self._term_names]

    def set_term_cfg(self, name: str, cfg: TerminationTermCfg):
        if name not in self._term_names:
            raise ValueError(f"No term '{name}'")
        idx = self._term_names.index(name)
        self._term_cfgs[idx] = cfg

    def get_term_cfg(self, name: str) -> TerminationTermCfg:
        if name not in self._term_names:
            raise ValueError(f"No term '{name}'")
        return self._term_cfgs[self._term_names.index(name)]

    def _prepare_terms(self):
        # called by ManagerBase.__init__
        items = self.cfg.items() if isinstance(self.cfg, dict) else self.cfg.__dict__.items()
        for name, term_cfg in items:
            if term_cfg is None:
                continue
            if not isinstance(term_cfg, TerminationTermCfg):
                raise TypeError(f"Expected TerminationTermCfg for '{name}'")
            self._resolve_common_term_cfg(name, term_cfg, min_argc=1)
            self._term_names.append(name)
            self._term_cfgs.append(term_cfg)
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
