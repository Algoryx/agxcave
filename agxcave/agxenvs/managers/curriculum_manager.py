from __future__ import annotations

from typing import TYPE_CHECKING, cast
from collections.abc import Callable, Sequence
from prettytable import PrettyTable

from .manager_base import ManagerBase, ManagerTermBase
from .manager_term_cfg import CurriculumResult, CurriculumTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class CurriculumManager(ManagerBase):
    """Manager to implement and execute specific curricula.

    The curriculum manager updates various quantities of the environment subject to a training curriculum by
    calling a list of terms. These help stabilize learning by progressively making the learning tasks harder
    as the agent improves.

    The curriculum terms are parsed from a config class containing the manager's settings and each term's
    parameters. Each curriculum term should instantiate the :class:`CurriculumTermCfg` class.
    """

    _env: ManagerBasedEnv
    """The environment instance."""

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        """Initialize the manager.

        Args:
            cfg: The configuration object or dictionary (``dict[str, CurriculumTermCfg]``)
            env: An environment object.

        Raises:
            TypeError: If curriculum term is not of type :class:`CurriculumTermCfg`.
            ValueError: If curriculum term configuration does not satisfy its function signature.
        """
        # create buffers to parse and store terms
        self._term_names: list[str] = list()
        self._term_cfgs: list[CurriculumTermCfg] = list()
        self._class_terms: list[ManagerTermBase] = []

        # call the base class constructor (this will parse the terms config)
        super().__init__(cfg, env)

        # prepare logging
        self._curriculum_state: dict[str, dict[str, float]] = {term_name: {} for term_name in self._term_names}

    def __str__(self) -> str:
        """Returns: A string representation for curriculum manager."""
        msg = f"<CurriculumManager> contains {len(self._term_names)} active terms.\n"

        # create table for term information
        table = PrettyTable()
        table.title = "Active Curriculum Terms"
        table.field_names = ["Index", "Name"]
        # set alignment of table columns
        table.align["Name"] = "l"
        # add info on each term
        for index, name in enumerate(self._term_names):
            table.add_row([index, name])
        # convert table to string
        msg += table.get_string()
        msg += "\n"

        return msg

    """
    Properties.
    """

    @property
    def active_terms(self) -> list[str]:
        """Name of active curriculum terms."""
        return self._term_names

    def get_term(self, name: str) -> Callable[..., CurriculumResult] | ManagerTermBase:
        """Return the registered callable, including the instantiated stateful term.

        This is the same object used by compute and reset, not its class or its
        last returned metrics. Unknown names raise ``ValueError``.
        """
        # Shared resolution has already replaced configured term classes with instances.
        return cast(
            Callable[..., CurriculumResult] | ManagerTermBase, self._term_cfgs[self._term_names.index(name)].func
        )

    """
    Operations.
    """

    def reset(self) -> dict[str, float]:
        """Collect the last computed metrics, then reset class-based term instances.

        Metrics are returned as ``Curriculum/<term>/<metric>`` with plain float
        values. Terms returning ``None`` or an empty dictionary produce no
        metrics, but class-based terms are still reset.
        This method does not compute curricula or clear their last results.

        Returns:
            Dictionary of metric names and their last computed values.
        """
        extras = self._get_reset_metrics()
        # Reset the same instances selected during registration.
        for term in self._class_terms:
            term.reset()
        # return logged information
        return extras

    def get_step_metrics(self) -> dict[str, float]:
        """Snapshot the last computed curriculum values in term-defined units."""
        return {
            f"Curriculum/{term_name}/{key}": value
            for term_name, term_state in self._curriculum_state.items()
            for key, value in term_state.items()
        }

    def _get_reset_metrics(self) -> dict[str, float]:
        """Return the same metrics as `get_step_metrics`."""
        return self.get_step_metrics()

    def compute(self) -> None:
        """Execute curricula and copy their named float metrics.

        Terms return ``dict[str, float] | None`` and convert their own tensor or
        NumPy values. ``None`` is stored as an empty dictionary. Each call
        replaces the previous result used by reset logs and iterable display.
        """
        # iterate over all the curriculum terms
        for name, term_cfg in zip(self._term_names, self._term_cfgs):
            # Term classes were instantiated by _resolve_common_term_cfg, so func is a callable term here.
            func = cast(Callable[..., CurriculumResult], term_cfg.func)
            state = func(self._env, **term_cfg.params)
            self._curriculum_state[name] = {} if state is None else state.copy()

    def get_active_iterable_terms(self) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns the active terms as iterable sequence of tuples.

        Each tuple contains a term name and its last computed metrics as floats.
        Named metrics follow dictionary insertion order. Terms without metrics
        (including before the first compute) are omitted. This method does not
        execute curriculum terms.

        Returns:
            The active terms.
        """

        return [(name, list(metrics.values())) for name, metrics in self._curriculum_state.items() if metrics]

    """
    Helper functions.
    """

    def _prepare_terms(self):
        # check if config is dict already
        if isinstance(self.cfg, dict):
            cfg_items = self.cfg.items()
        else:
            cfg_items = self.cfg.__dict__.items()
        # iterate over all the terms
        for term_name, term_cfg in cfg_items:
            # check for non config
            if term_cfg is None:
                continue
            # check if the term is a valid term config
            if not isinstance(term_cfg, CurriculumTermCfg):
                raise TypeError(
                    f"Configuration for the term '{term_name}' is not of type CurriculumTermCfg."
                    f" Received: '{type(term_cfg)}'."
                )
            # resolve common parameters
            self._resolve_common_term_cfg(term_name, term_cfg)
            # add name and config to list
            self._term_names.append(term_name)
            self._term_cfgs.append(term_cfg)
            # Track class-based objects directly for reset callbacks.
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_terms.append(term_cfg.func)
