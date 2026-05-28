from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from prettytable import PrettyTable
import torch

from agxcave.agxenvs.managers.manager_base import ManagerBase
from agxcave.agxenvs.scripted_control import ScriptedControllerBase, ScriptedControllerCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class ScriptedControlManager(ManagerBase):
    """Manager that lets a scripted controller override task actions."""

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        self._controller_name: str | None = None
        self._controller: ScriptedControllerBase | None = None
        super().__init__(cfg, env)

    def __str__(self) -> str:
        table = PrettyTable(["Name", "Enabled"])
        if self._controller_name is not None and self._controller is not None:
            table.add_row([self._controller_name, "OK"])
        return "<ScriptedControlManager>\n" + table.get_string() + "\n"

    @property
    def active_terms(self) -> list[str]:
        return [self._controller_name] if self._controller_name is not None else []

    def get_active_iterable_terms(self) -> Sequence[tuple[str, Sequence[float]]]:
        return []

    def reset(self) -> dict[str, float]:
        info: dict[str, float | list[str]] = {}
        if self._controller is not None:
            self._controller.reset()
            info["scripted_control_info"] = list(self._controller.get_info())
        return info

    def compute(self) -> tuple[torch.Tensor | None, dict]:
        info: dict[str, object] = {}
        if self._controller is None:
            info["scripted_control_override"] = 0
            return None, info
        if self._controller.is_complete():
            info["scripted_control_override"] = 0
            info["scripted_control_completed"] = True
            info["scripted_control_terminate_episode"] = True
            return None, info

        action = self._controller.get_action()
        info["scripted_control_info"] = list(self._controller.get_info())
        if action is None:
            info["scripted_control_override"] = 0
            return None, info

        info["scripted_control_override"] = 1
        info["scripted_control_name"] = self._controller_name
        info["scripted_control_completed"] = self._controller.is_complete()
        return torch.as_tensor(action, device=self._env.device, dtype=torch.float32), info

    def _prepare_terms(self):
        cfg = self.cfg
        if isinstance(cfg, ScriptedControllerCfg):
            term_name = type(cfg).__name__
            term_cfg = cfg
        else:
            manager_cfg_items = {k: v for k, v in self.cfg.__dict__.items() if not k.startswith("__")}
            term_name = None
            term_cfg = None
            for candidate_name, candidate_cfg in manager_cfg_items.items():
                if isinstance(candidate_cfg, ScriptedControllerCfg):
                    term_name = candidate_name
                    term_cfg = candidate_cfg
                    break
            if term_cfg is None or term_name is None:
                return

        if not term_cfg.enabled:
            return

        self._controller_name = term_name
        self._controller = term_cfg.class_type(self._env, term_cfg)
