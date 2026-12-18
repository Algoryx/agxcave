from __future__ import annotations

from prettytable import PrettyTable
from typing import TYPE_CHECKING, cast

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import TerminationTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class TerminationManager(ManagerBase):
    """Aggregates multiple TerminationTermCfg into a single-env done / timeout."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self, cfg: object, env: ManagerBasedEnv):
        # lists populated by _prepare_terms()
        self._term_names: list[str] = []
        self._term_cfgs: list[TerminationTermCfg] = []
        self._class_term_cfgs: list[TerminationTermCfg] = []
        super().__init__(cfg, env)

        # per-term done flags (bool) and aggregated flags
        self._term_dones = {name: False for name in self._term_names}
        self._truncated = False  # timeout
        self._terminated = False  # non-timeout

    # ------------------------------------------------------------------ #
    # Printable
    # ------------------------------------------------------------------ #
    def __str__(self) -> str:
        msg = f"<TerminationManager> with {len(self._term_names)} terms\n"
        tbl = PrettyTable(["Idx", "Name", "TimeOut"])
        for i, name in enumerate(self._term_names):
            tbl.add_row([i, name, self._term_cfgs[i].time_out])
        return msg + tbl.get_string()

    # ------------------------------------------------------------------ #
    # Public helpers
    # ------------------------------------------------------------------ #
    @property
    def active_terms(self) -> list[str]:
        return self._term_names

    @property
    def dones(self) -> bool:
        """Union of terminated & truncated."""
        return self._terminated or self._truncated

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def time_outs(self) -> bool:
        return self._truncated

    # ------------------------------------------------------------------ #
    # RL-loop hooks
    # ------------------------------------------------------------------ #
    def reset(self) -> dict[str, float]:
        """Return episode counts and clear internal flags."""
        extras = self._get_reset_metrics()
        for name in self._term_dones:
            self._term_dones[name] = False

        self._terminated = False
        self._truncated = False

        # reset any stateful objects
        for cfg in self._class_term_cfgs:
            # _prepare_terms only adds terms whose func is a ManagerTermBase instance to _class_term_cfgs.
            cast(ManagerTermBase, cfg.func).reset()

        return extras

    def get_step_metrics(self) -> dict[str, float]:
        """Snapshot current per-term termination flags as zero/one counts."""
        return {f"Episode_Termination/{name}": int(flag) for name, flag in self._term_dones.items()}

    def _get_reset_metrics(self) -> dict[str, float]:
        """Return the same metrics as `get_step_metrics`."""
        return self.get_step_metrics()

    def compute(self) -> bool:
        """Evaluate all terms, update internal flags, return union."""
        self._truncated = False
        self._terminated = False

        for name, cfg in zip(self._term_names, self._term_cfgs):
            val = bool(cfg.func(self._env, **cfg.params))
            self._term_dones[name] = val
            if cfg.time_out:
                self._truncated |= val
            else:
                self._terminated |= val

        return self.dones

    # ------------------------------------------------------------------ #
    # Small utility accessors
    # ------------------------------------------------------------------ #
    def get_term(self, name: str) -> bool:
        return self._term_dones[name]

    # ManagerBase requires this hook; we drop env_idx entirely.
    def get_active_iterable_terms(self, *_, **__) -> list[tuple[str, list[int]]]:
        return [(name, [int(flag)]) for name, flag in self._term_dones.items()]

    # ------------------------------------------------------------------ #
    # Dynamic term editing (optional)
    # ------------------------------------------------------------------ #
    def set_term_cfg(self, name: str, cfg: TerminationTermCfg):
        if name not in self._term_names:
            raise ValueError(f"No term '{name}'.")
        idx = self._term_names.index(name)
        self._term_cfgs[idx] = cfg

    def get_term_cfg(self, name: str) -> TerminationTermCfg:
        if name not in self._term_names:
            raise ValueError(f"No term '{name}'.")
        return self._term_cfgs[self._term_names.index(name)]

    # ------------------------------------------------------------------ #
    # Internal — parse cfg into term lists
    # ------------------------------------------------------------------ #
    def _prepare_terms(self) -> None:
        """
        Build the three internal lists:

            self._term_names        list[str]
            self._term_cfgs         list[TerminationTermCfg]
            self._class_term_cfgs   subset whose .func is a ManagerTermBase
        """
        # 1) grab *both* class-level and instance-level attributes -----------
        cfg_items = {
            k: v  # attributes defined on the dataclass *class*
            for k, v in vars(self.cfg.__class__).items()
            if not k.startswith("__")
        }
        cfg_items.update(self.cfg.__dict__)  # instance overrides class

        # 2) iterate over every entry ---------------------------------------
        for name, term_cfg in cfg_items.items():
            if term_cfg is None or callable(term_cfg):  # allow disabled terms
                continue
            if not isinstance(term_cfg, TerminationTermCfg):
                raise TypeError(f"Config for term '{name}' is not TerminationTermCfg.")

            # a) basic sanity
            if not isinstance(term_cfg.time_out, bool):
                raise TypeError(f"Term '{name}': time_out must be bool, got {type(term_cfg.time_out)}.")

            # b) register & resolve common kwargs (noise etc.)
            self._resolve_common_term_cfg(name, term_cfg)

            # c) store
            self._term_names.append(name)
            self._term_cfgs.append(term_cfg)

            # d) keep track of *stateful* functions that need reset()
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
