# agxcave/agxenvs/managers/event_manager.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from prettytable import PrettyTable

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import EventTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class EventManager(ManagerBase):
    """Single-env reset events with separate application and bookkeeping.

    ``apply("reset")`` executes events after scene reset. ``reset()`` logs and
    clears metrics and resets stateful terms after dependent managers reset.
    """

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        """
        Args:
            cfg: A config object (or dict) whose attributes are EventTermCfg instances.
                 Each EventTermCfg.mode must be "reset".
            env: The single AGX environment.
        """
        self._term_names: list[str] = []
        self._term_cfgs: list[EventTermCfg] = []
        self._class_term_cfgs: list[EventTermCfg] = []
        super().__init__(cfg, env)
        # ManagerBase.__init__ will invoke self._prepare_terms(), which populates:
        #   self._term_names       (list[str])
        #   self._term_cfgs        (list[EventTermCfg])
        #   self._class_term_cfgs  (subset of those where func is ManagerTermBase)
        # containing only mode="reset" terms.

    def __str__(self) -> str:
        """Returns: A string representation for event manager."""
        msg = f"<EventManager> contains {len(self._term_names)} active terms.\n"

        # add info on each mode
        # create table for term information
        table = PrettyTable()
        table.title = "Active Event Terms in Mode: Reset"
        # add table headers based on mode
        table.field_names = ["Index", "Name"]
        table.align["Name"] = "l"
        for index, name in enumerate(self._term_names):
            table.add_row([index, name])
        # convert table to string
        msg += table.get_string()
        msg += "\n"

        return msg

    @property
    def active_terms(self) -> list[str]:
        """
        The list of reset-mode term names.
        """
        return list(self._term_names)

    # ------------------------------------------------------------------
    # manager API
    # ------------------------------------------------------------------

    def get_active_iterable_terms(self, *_, **__) -> list[tuple[str, list[float]]]:
        # Reset events have no per-step values to show.
        return []

    def reset(self) -> dict[str, float]:
        """Log/clear event metrics and reset stateful event terms.

        This does not execute event functions. The environment calls
        ``apply("reset")`` after scene reset, then resets dependent managers
        before calling this bookkeeping method.
        """
        extras: dict[str, float] = {}

        # If there are no terms configured, just return empty.
        if len(self._term_cfgs) == 0:
            return extras

        # Loop over every reset-mode term
        for term_cfg in self._term_cfgs:
            # Collect metrics before clearing stateful event terms.
            if isinstance(term_cfg.func, ManagerTermBase) and hasattr(term_cfg.func, "metrics"):
                for m_name, m_value in term_cfg.func.metrics.items():
                    # Compute mean if it’s a Tensor or a list of floats
                    if isinstance(m_value, torch.Tensor):
                        extras[m_name] = float(m_value.cpu().mean().item())
                    elif isinstance(m_value, (list, tuple)):
                        # assume a list of float‐compatible entries; an empty list has no mean and is skipped
                        if len(m_value) > 0:
                            extras[m_name] = float(torch.tensor(m_value, device=self.device).mean().item())
                    else:
                        # If it’s a single float, just record as float(m_value)
                        try:
                            extras[m_name] = float(m_value)
                        except Exception:
                            pass

                # Finally, zero out any stored metrics so next episode starts fresh
                for m_name in term_cfg.func.metrics:
                    term_cfg.func.metrics[m_name] = torch.tensor(0.0, device=self.device)

            if isinstance(term_cfg.func, ManagerTermBase):
                term_cfg.func.reset()

        return extras

    def apply(self, mode: str) -> None:
        """Execute reset events in configured order, without clearing term state."""
        if mode != "reset":
            raise ValueError(f"[EventManager AGX] Unsupported mode '{mode}'. Only 'reset' is allowed.")
        for term_cfg in self._term_cfgs:
            term_cfg.func(self._env, **term_cfg.params)

    def _prepare_terms(self) -> None:
        """
        Populates three internal lists:
          - self._term_names      : list[str]
          - self._term_cfgs       : list[EventTermCfg]
          - self._class_term_cfgs : subset whose func is ManagerTermBase

        Steps:
        1) Gather class‐level and instance‐level attributes from self.cfg.
        2) For each entry:
           - Skip if None.
           - Ensure it is EventTermCfg.
           - Ensure term_cfg.mode == "reset".
           - Call _resolve_common_term_cfg(name, term_cfg, min_argc=1).
           - Append name to self._term_names, cfg to self._term_cfgs.
           - If func is ManagerTermBase, append cfg to self._class_term_cfgs.
        """
        self._term_names: list[str] = []
        self._term_cfgs: list[EventTermCfg] = []
        self._class_term_cfgs: list[EventTermCfg] = []

        # 1) Collect both class‐level and instance‐level attributes from cfg
        cfg_items = {k: v for k, v in vars(self.cfg.__class__).items() if not k.startswith("__")}
        cfg_items.update(self.cfg.__dict__)

        # 2) Iterate over config entries
        for name, term_cfg in cfg_items.items():
            if term_cfg is None or callable(term_cfg):
                continue

            # a) Must be an EventTermCfg
            if not isinstance(term_cfg, EventTermCfg):
                raise TypeError(f"Config entry '{name}' is not an EventTermCfg (got {type(term_cfg)}).")

            # b) Only 'reset' mode is allowed
            if term_cfg.mode != "reset":
                raise ValueError(f"Event term '{name}' has mode '{term_cfg.mode}', but only 'reset' is allowed.")

            # c) Resolve common parameters (checks, defaults, etc.)
            self._resolve_common_term_cfg(name, term_cfg, min_argc=1)

            # d) Store name and cfg
            self._term_names.append(name)
            self._term_cfgs.append(term_cfg)

            # e) Track ManagerTermBase subclasses for metrics
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
