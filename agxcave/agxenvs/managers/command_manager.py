from __future__ import annotations

import torch
from prettytable import PrettyTable
from typing import TYPE_CHECKING

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

if TYPE_CHECKING:
    from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg

class CommandTerm(ManagerTermBase):
    """Base-class: sample a command once per episode, keep optional metrics."""

    def __init__(self, cfg: CommandTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)          # gives self.device, etc.
        self.metrics: dict[str, torch.Tensor] = {}

        # draw the very first command so .command is valid immediately
        self._resample()

    # ------------------------------------------------------------------ #
    # Episode lifecycle
    # ------------------------------------------------------------------ #
    def reset(self) -> dict[str, float]:
        """Resample command; return current averaged metrics (scalar floats)."""
        extras = {n: v.item() for n, v in self.metrics.items()}
        for v in self.metrics.values():
            v.zero_()
        self._resample()
        return extras

    def compute(self, dt: float):
        """Call every sim-step – subclasses usually refresh metrics here."""
        self._update_metrics()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _resample(self):
        """Uniformly sample each element within its range."""
        raise NotImplementedError
    
    def _update_metrics(self):
        """Call every physics step **after** simulation to refresh self.error."""
        raise NotImplementedError

class CommandManager(ManagerBase):
    """Holds an arbitrary set of CommandTerm objects and drives them each step."""

    # --------------------------------------------------------------------- #
    # Construction
    # --------------------------------------------------------------------- #
    def __init__(self, cfg: object | dict[str, CommandTermCfg], env: ManagerBasedEnv):
        """
        Parameters
        ----------
        cfg : object | dict
            Either a simple *dict*  (``{name: CommandTermCfg}``) **or** a
            dataclass/namespace whose attributes are the term configs.
        env : ManagerBasedRLEnv
            The environment that owns this manager.
        """
        # container where _prepare_terms will store built terms
        self._terms: dict[str, CommandTerm] = {}

        # let the parent keep a reference to cfg / env *and* trigger _prepare_terms
        super().__init__(cfg, env)

        # convenience lookup: aggregated debug-vis flag
        self.debug_vis = any(term.cfg.debug_vis for term in self._terms.values())

    # --------------------------------------------------------------------- #
    # Printable
    # --------------------------------------------------------------------- #
    def __str__(self) -> str:
        tbl = PrettyTable()
        tbl.title = "Active Command Terms"
        tbl.field_names = ["#", "Name", "Type", "Debug-Vis"]
        tbl.align["Name"] = "l"

        for i, (n, t) in enumerate(self._terms.items()):
            tbl.add_row([i, n, t.__class__.__name__, t.cfg.debug_vis])

        return f"<CommandManager  with  {len(self._terms)}  terms>\n" + tbl.get_string()

    # --------------------------------------------------------------------- #
    # Public helpers
    # --------------------------------------------------------------------- #
    @property
    def active_terms(self) -> list[str]:
        """List of names of *enabled* terms."""
        return list(self._terms.keys())

    def get_command(self, name: str) -> torch.Tensor:
        """Return the *current* command tensor of the named term."""
        return self._terms[name].command

    def get_term(self, name: str) -> CommandTerm:
        """Return the term instance itself (for fine-grained control)."""
        return self._terms[name]

    # ------------------------------------------------------------------ #
    # RL-loop hooks
    # ------------------------------------------------------------------ #
    def reset(self) -> dict[str, float]:
        extras = {}
        for name, term in self._terms.items():
            metrics = term.reset()
            for m, v in metrics.items():
                extras[f"Metrics/{name}/{m}"] = v
        return extras

    def compute(self, dt: float):
        for term in self._terms.values():
            term.compute(dt)

    def get_active_iterable_terms(self):
        """Return [(name, command-list), …] for the single AGX env."""
        return [
            (name, term.command.detach().cpu().tolist())
            for name, term in self._terms.items()
        ]

    # --------------------------------------------------------------------- #
    # Debug helpers
    # --------------------------------------------------------------------- #
    def set_debug_vis(self, debug_vis: bool):
        """Enable/disable visualization for *all* terms (if supported)."""
        for term in self._terms.values():
            term.set_debug_vis(debug_vis)

    # ------------------------------------------------------------------ #
    # Debug-vis passthrough
    # ------------------------------------------------------------------ #
    def set_debug_vis(self, on: bool):
        for term in self._terms.values():
            term.set_debug_vis(on)

    # ------------------------------------------------------------------ #
    # Internal: build terms from cfg
    # ------------------------------------------------------------------ #
    def _prepare_terms(self):
        cfg_items = self.cfg.items() if isinstance(self.cfg, dict) else vars(self.cfg).items()
        for name, term_cfg in cfg_items:
            if term_cfg is None:
                continue
            if not isinstance(term_cfg, CommandTermCfg):
                raise TypeError(f"Config for term '{name}' must derive from CommandTermCfg")
            term = term_cfg.class_type(term_cfg, self._env)
            if not isinstance(term, CommandTerm):
                raise TypeError(f"'{name}' did not return a CommandTerm")
            self._terms[name] = term