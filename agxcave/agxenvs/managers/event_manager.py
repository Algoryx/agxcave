from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from prettytable import PrettyTable

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import EventTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class EventManager(ManagerBase):
    """Manage reset events for a single environment.

    The environment calls ``apply("reset")`` after scene reset and before
    relaxation. It then calls ``reset()`` after dependent managers reset to
    collect metrics and clear stateful event terms.
    """

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        """Initialize event terms from configuration attributes.

        Args:
            cfg: Configuration object with EventTermCfg attributes in reset mode.
                None and callable attributes are ignored.
            env: The environment passed to event functions.
        """
        self._term_names: list[str] = []
        self._term_cfgs: list[EventTermCfg] = []
        self._class_term_cfgs: list[EventTermCfg] = []
        super().__init__(cfg, env)

    def __str__(self) -> str:
        """Return a table of active reset events."""
        msg = f"<EventManager> contains {len(self._term_names)} active terms.\n"

        table = PrettyTable()
        table.title = "Active Event Terms in Mode: Reset"
        table.field_names = ["Index", "Name"]
        table.align["Name"] = "l"
        for index, name in enumerate(self._term_names):
            table.add_row([index, name])
        msg += table.get_string()
        msg += "\n"

        return msg

    @property
    def active_terms(self) -> list[str]:
        """Return a copy of the reset-event names in application order."""
        return list(self._term_names)

    def get_term_cfg(self, name: str) -> EventTermCfg:
        """Return the active configuration used when applying the reset event."""
        if name not in self._term_names:
            raise ValueError(f"Reset event '{name}' not found.")
        return self._term_cfgs[self._term_names.index(name)]

    def get_active_iterable_terms(self, *_, **__) -> list[tuple[str, list[float]]]:
        """Return no display terms because reset events have no per-step values."""
        return []

    def reset(self) -> dict[str, float]:
        """Collect and clear event metrics, then reset each stateful term.

        Event functions are executed separately by ``apply("reset")``.
        Tensor and nonempty sequence metrics are averaged; other values are
        converted to floats when possible. Stored metrics are replaced with
        scalar zero tensors before calling each term's reset method.

        Returns:
            Metric names mapped to float values. Later terms overwrite duplicate
            names; empty sequences and values that cannot be converted are omitted.
        """
        extras: dict[str, float] = {}

        if len(self._term_cfgs) == 0:
            return extras

        for term_cfg in self._term_cfgs:
            if isinstance(term_cfg.func, ManagerTermBase) and hasattr(term_cfg.func, "metrics"):
                for m_name, m_value in term_cfg.func.metrics.items():
                    if isinstance(m_value, torch.Tensor):
                        extras[m_name] = float(m_value.cpu().mean().item())
                    elif isinstance(m_value, (list, tuple)):
                        if len(m_value) > 0:
                            extras[m_name] = float(torch.tensor(m_value, device=self.device).mean().item())
                    else:
                        try:
                            extras[m_name] = float(m_value)
                        except Exception:
                            pass

                for m_name in term_cfg.func.metrics:
                    term_cfg.func.metrics[m_name] = torch.tensor(0.0, device=self.device)

            if isinstance(term_cfg.func, ManagerTermBase):
                term_cfg.func.reset()

        return extras

    def apply(self, mode: str) -> None:
        """Execute events in configured order; only reset mode is supported.

        This does not collect metrics or call stateful terms' reset methods.
        """
        if mode != "reset":
            raise ValueError(f"[EventManager AGX] Unsupported mode '{mode}'. Only 'reset' is allowed.")
        for term_cfg in self._term_cfgs:
            term_cfg.func(self._env, **term_cfg.params)

    def _prepare_terms(self) -> None:
        """Validate and resolve configured reset events, tracking stateful terms.

        Instance attributes override class attributes. None and callable entries
        are skipped; all other entries must be EventTermCfg objects in reset mode.
        """
        self._term_names: list[str] = []
        self._term_cfgs: list[EventTermCfg] = []
        self._class_term_cfgs: list[EventTermCfg] = []

        cfg_items = {k: v for k, v in vars(self.cfg.__class__).items() if not k.startswith("__")}
        cfg_items.update(self.cfg.__dict__)

        for name, term_cfg in cfg_items.items():
            if term_cfg is None or callable(term_cfg):
                continue

            if not isinstance(term_cfg, EventTermCfg):
                raise TypeError(f"Config entry '{name}' is not an EventTermCfg (got {type(term_cfg)}).")

            if term_cfg.mode != "reset":
                raise ValueError(f"Event term '{name}' has mode '{term_cfg.mode}', but only 'reset' is allowed.")

            self._resolve_common_term_cfg(name, term_cfg)

            self._term_names.append(name)
            self._term_cfgs.append(term_cfg)

            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
