from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Any
import torch
from prettytable import PrettyTable

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

# -----------------------------------------------------------------------------
# Term base‑class
# -----------------------------------------------------------------------------


class CommandTerm(ManagerTermBase):
    """Sample a *task-space* command once per episode and track metrics.

    Sub-classes must implement:
    * `self._resample()`   — choose a new command tensor and call
                             `self._apply_command(cmd)`
    * `_update_metrics()`  — update `self.metrics` dict each physics step
    """

    cfg: CommandTermCfg

    def __init__(self, cfg: CommandTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)  # gives self.device, etc.
        self.metrics: Dict[str, torch.Tensor] = {}
        self._command: torch.Tensor | None = None
        self._override: torch.Tensor | None = None
        # Draw an initial command so that .command is immediately valid
        self._resample()

        if self.cfg.debug_vis:  # turn marker on if requested
            self.set_debug_vis(True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def command(self) -> torch.Tensor:  # (d,)
        assert self._command is not None, "Command tensor is not initialised."
        return self._command

    @property
    def is_overridden(self) -> bool:
        """Whether this term is currently holding a manually supplied command."""
        return self._override is not None

    def set_override(self, command: torch.Tensor) -> None:
        """Hold ``command`` until :meth:`clear_override` is called."""
        override = torch.as_tensor(command, device=self.device, dtype=torch.float32)
        if override.dim() != 1:
            raise ValueError(f"Command overrides must be 1-D (got shape {list(override.shape)})")
        if override.numel() != self.command.numel():
            raise ValueError(f"Command override has {override.numel()} values, expected {self.command.numel()}")
        self._override = override.detach().clone()
        self._apply_command(self._override)

    def clear_override(self) -> None:
        """Resume normal command generation by immediately sampling a command."""
        self._override = None
        self._resample()

    # ------------------------------------------------------------------
    # RL‑loop hooks
    # ------------------------------------------------------------------

    def reset(self) -> Dict[str, float]:
        """Reset metrics and restore either the manual or a sampled command."""
        extras = {n: v.item() for n, v in self.metrics.items()}
        for v in self.metrics.values():  # clear in‑place → keeps graph intact
            v.zero_()
        if self._override is None:
            self._resample()
        else:
            self._apply_command(self._override)
        if self.cfg.debug_vis:
            self.set_debug_vis(True)
        return extras

    def compute(self, dt: float):  # called every sim‑step AFTER physics
        self._update_metrics()

    def set_debug_vis(self, debug_vis: bool):
        pass  # ← base class now does nothing

    def close(self) -> None:
        """Release term-owned resources before scene/simulation teardown."""

    # ------------------------------------------------------------------
    # Helpers for sub‑classes
    # ------------------------------------------------------------------

    def _set_command(self, tensor: torch.Tensor):
        if tensor.dim() != 1:
            raise ValueError("Command tensors must be 1-D (got shape %s)" % list(tensor.shape))
        self._command = tensor.to(self.device)

    def _apply_command(self, tensor: torch.Tensor) -> None:
        """Set a command and update state that depends on its value."""
        self._set_command(tensor)
        self._on_command_changed()

    def _on_command_changed(self) -> None:
        """Update term-specific state after a sampled or overridden command changes."""
        return

    # ------------------------------------------------------------------
    # Abstracts to implement
    # ------------------------------------------------------------------

    def _resample(self):
        raise NotImplementedError

    def _update_metrics(self):
        raise NotImplementedError


# -----------------------------------------------------------------------------
# Manager
# -----------------------------------------------------------------------------


class CommandManager(ManagerBase):
    """Collects *CommandTerm* objects and orchestrates them each frame."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, cfg: object | Dict[str, "CommandTermCfg"], env: "ManagerBasedEnv"):
        # Container for terms – needed before super().__init__ triggers _prepare_terms
        self._terms: Dict[str, CommandTerm] = {}
        self._term_names: list[str] = []
        super().__init__(cfg, env)  # builds terms via _prepare_terms
        # Aggregate flag after terms exist
        self.debug_vis: bool = any(t.cfg.debug_vis for t in self._terms.values())

    # ------------------------------------------------------------------
    # Printable helper
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        tbl = PrettyTable(["#", "Name", "Type", "Debug-Vis"])
        for idx, name in enumerate(self._term_names):
            term = self._terms[name]
            tbl.add_row([idx, name, term.__class__.__name__, term.cfg.debug_vis])
        return f"<CommandManager with {len(self._term_names)} terms>\n" + tbl.get_string()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def active_terms(self) -> list[str]:
        return list(self._term_names)

    def get_command(self, name: str) -> torch.Tensor:
        return self._terms[name].command

    def get_term(self, name: str) -> CommandTerm:
        return self._terms[name]

    def set_override(self, name: str, command: torch.Tensor) -> None:
        """Ask a command term to retain a manually supplied command."""
        self._terms[name].set_override(command)

    def clear_override(self, name: str) -> None:
        """Ask a command term to resume its normal generation lifecycle."""
        self._terms[name].clear_override()

    @property
    def total_command_dim(self) -> int:
        return sum(term.command.numel() for term in self._terms.values())

    # ------------------------------------------------------------------
    # RL‑loop hooks
    # ------------------------------------------------------------------

    def reset(self) -> Dict[str, float]:
        extras: Dict[str, float] = {}
        for name, term in self._terms.items():
            stats = term.reset()
            for k, v in stats.items():
                extras[f"Metrics/{name}/{k}"] = v
        return extras

    def compute(self, dt: float):
        for term in self._terms.values():
            term.compute(dt)

    def get_active_iterable_terms(self):
        return [(n, t.command.detach().cpu().tolist()) for n, t in self._terms.items()]

    # ------------------------------------------------------------------
    # Debug‑vis passthrough
    # ------------------------------------------------------------------

    def set_debug_vis(self, on: bool):
        for term in self._terms.values():
            term.set_debug_vis(on)

    def close(self) -> None:
        """Close private command visuals while the simulation is still alive."""
        for term in self._terms.values():
            term.close()

    # ------------------------------------------------------------------
    # Internal – build terms
    # ------------------------------------------------------------------

    def _prepare_terms(self):
        """Instantiate terms from cfg exactly like ActionManager does."""
        if isinstance(self.cfg, dict):
            cfg_items = list(self.cfg.items())
        else:  # dataclass or namespace – collect class attrs then instance attrs
            cfg_dict: Dict[str, Any] = {k: v for k, v in vars(self.cfg.__class__).items() if not k.startswith("__")}
            cfg_dict.update(self.cfg.__dict__)
            cfg_items = list(cfg_dict.items())

        for name, term_cfg in cfg_items:
            if term_cfg is None or callable(term_cfg):
                continue  # ignore placeholders / functions
            if not isinstance(term_cfg, CommandTermCfg):
                raise TypeError(f"Config entry '{name}' is not a CommandTermCfg (got {type(term_cfg)})")
            term: CommandTerm = term_cfg.class_type(term_cfg, self._env)
            if not isinstance(term, CommandTerm):
                raise TypeError(f"'{name}' did not return a CommandTerm (got {type(term)})")

            self._terms[name] = term
            self._term_names.append(name)
