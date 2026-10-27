# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from collections.abc import Callable, Mapping, Sequence
from prettytable import PrettyTable
import torch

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
        self._class_term_cfgs: list[CurriculumTermCfg] = list()

        # call the base class constructor (this will parse the terms config)
        super().__init__(cfg, env)

        # prepare logging
        self._curriculum_state: dict[str, float | dict[str, float] | None] = {
            term_name: None for term_name in self._term_names
        }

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
        """Collect the last computed metrics, then reset stateful term instances.

        Scalars are logged as ``Curriculum/<term>`` and named metrics as
        ``Curriculum/<term>/<metric>``. Values are plain floats. Terms returning
        ``None`` or an empty mapping produce no metrics, but are still reset.
        This method does not compute curricula or clear their last results.

        Returns:
            Dictionary of metric names and their last computed values.
        """
        extras: dict[str, float] = {}
        for term_name, term_state in self._curriculum_state.items():
            if term_state is not None:
                # deal with dict
                if isinstance(term_state, dict):
                    # each key is a separate state to log
                    for key, value in term_state.items():
                        extras[f"Curriculum/{term_name}/{key}"] = value
                else:
                    # log directly if not a dict
                    extras[f"Curriculum/{term_name}"] = term_state
        # reset all the curriculum terms
        for term_cfg in self._class_term_cfgs:
            # _prepare_terms only adds terms whose func is a ManagerTermBase instance to _class_term_cfgs.
            cast(ManagerTermBase, term_cfg.func).reset()
        # return logged information
        return extras

    def compute(self) -> None:
        """Execute each curriculum and snapshot its optional scalar metrics.

        Accept real numbers, real one-element tensors, mappings of string names
        to those values, or ``None``. Store numbers as floats for consistent
        reset logs and iterable display. Each call replaces the previous result.

        Raises:
            TypeError: If a metric type or mapping key is unsupported.
            ValueError: If a tensor metric does not contain exactly one element.
        """
        # iterate over all the curriculum terms
        for name, term_cfg in zip(self._term_names, self._term_cfgs):
            # Term classes were instantiated by _resolve_common_term_cfg, so func is a callable term here.
            func = cast(Callable[..., CurriculumResult], term_cfg.func)
            state = func(self._env, **term_cfg.params)
            if state is None:
                self._curriculum_state[name] = None
            elif isinstance(state, Mapping):
                metrics: dict[str, float] = {}
                for key, value in state.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            f"Curriculum term '{name}' metric keys must be strings; received {type(key).__name__}."
                        )
                    metrics[key] = self._to_float(value, f"{name}/{key}")
                self._curriculum_state[name] = metrics
            else:
                self._curriculum_state[name] = self._to_float(state, name)

    def get_active_iterable_terms(self) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns the active terms as iterable sequence of tuples.

        Each tuple contains a term name and its last computed metrics as floats.
        Named metrics follow mapping insertion order. Terms returning ``None``
        (including before the first compute) are omitted. Empty mappings produce
        an empty value sequence. This method does not execute curriculum terms.

        Returns:
            The active terms.
        """

        terms: list[tuple[str, Sequence[float]]] = []

        for term_name, term_state in self._curriculum_state.items():
            if term_state is not None:
                if isinstance(term_state, dict):
                    data = list(term_state.values())
                else:
                    data = [term_state]
                terms.append((term_name, data))

        return terms

    """
    Helper functions.
    """

    @staticmethod
    def _to_float(value: object, metric_name: str) -> float:
        """Validate and snapshot one curriculum metric with an actionable error."""
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    f"Curriculum metric '{metric_name}' must contain exactly one element;"
                    f" received tensor shape {tuple(value.shape)}."
                )
            if value.is_complex():
                raise TypeError(f"Curriculum metric '{metric_name}' must be real; received a complex tensor.")
            return float(value.item())
        if isinstance(value, (float, int)):
            return float(value)
        raise TypeError(
            f"Curriculum metric '{metric_name}' must be a real number or a one-element tensor;"
            f" received {type(value).__name__}."
        )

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
            # check if the term is a class
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
