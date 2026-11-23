from __future__ import annotations

import copy
import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any
from collections.abc import Sequence

from agxcave.agxenvs.utils.string import string_to_callable, resolve_matching_names
from .manager_term_cfg import ManagerTermBaseCfg

if TYPE_CHECKING:
    import torch

    from agxcave.agxenvs import ManagerBasedEnv


class ManagerTermBase(ABC):
    """Parent for every manager term (reward, observation, action, …)."""

    metrics: dict[str, torch.Tensor | list[float] | tuple[float, ...] | float]
    """Optional per-episode metrics. Only set by terms that report metrics, so check with ``hasattr`` first."""

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        self.cfg = cfg
        self._env = env

    # convenience -----------------------------------------------------------
    @property
    def device(self) -> str:
        return "cpu"
        # return getattr(self._env, "device", torch.device("cpu"))

    # lifecycle -------------------------------------------------------------
    def reset(self) -> dict[str, float] | None:
        """Per-episode reset (override iff the term is stateful)."""
        return

    # main interface --------------------------------------------------------
    def __call__(self, *args, **kwargs) -> Any:
        """Compute and return the term's value."""
        raise NotImplementedError


class ManagerBase(ABC):
    """Base class for all AGX managers (actions, observations, rewards, events, terminations).

    A configuration of None skips term preparation. Subclasses that accept absent
    configuration initialize their bookkeeping before calling this constructor,
    allowing empty managers to support their normal lifecycle methods.
    """

    def __init__(self, cfg: object, env: Any):
        # deep copy the config to avoid external mutations
        self.cfg = copy.deepcopy(cfg)
        self._env = env
        # parse config to instantiate terms
        if self.cfg:
            self._prepare_terms()

    @property
    def device(self) -> str:
        """Device on which to perform computations."""
        return getattr(self._env, "device", "cpu")

    @property
    @abstractmethod
    def active_terms(self) -> list[str] | dict[str, list[str]]:
        """Names of active terms handled by this manager."""
        raise NotImplementedError

    def reset(self) -> dict[str, float]:
        """Capture reset metrics, reset manager state, and return the metrics."""
        return self._get_reset_metrics()

    def get_step_metrics(self) -> dict[str, float]:
        """Return a fresh snapshot for step reporting without changing state.

        Reads do not evaluate or reset terms. Managers own metric names and
        units; managers without snapshot metrics return an empty dictionary.
        """
        return {}

    def _get_reset_metrics(self) -> dict[str, float]:
        """Return a fresh snapshot for reset reporting without changing state.

        Called by reset before clearing manager state or resetting terms.
        Reset metrics may differ from get_step_metrics(), for example episode
        sums instead of step rates. Managers without reset metrics return an
        empty dictionary.
        """
        return {}

    def find_terms(self, name_keys: str | Sequence[str]) -> list[str]:
        """Find term names matching regex keys."""
        if isinstance(self.active_terms, dict):
            all_names = [n for names in self.active_terms.values() for n in names]
        else:
            all_names = self.active_terms
        return resolve_matching_names(name_keys, all_names)[1]

    @abstractmethod
    def get_active_iterable_terms(self) -> Sequence[tuple[str, Sequence[float]]]:
        """Return iterable of (term_name, values) for a given env index."""
        raise NotImplementedError

    @abstractmethod
    def _prepare_terms(self):
        """Instantiate terms based on self.cfg."""
        # Define the storage
        raise NotImplementedError

    """
    Helper functions.
    """

    def _resolve_common_term_cfg(self, term_name: str, term_cfg: ManagerTermBaseCfg) -> None:
        """
        Common validation/resolution for a single term config.
        Resolves strings, instantiates supported classes, and validates the
        actual ``func(env, **params)`` call without executing the term.
        """
        # validate config type
        if not isinstance(term_cfg, ManagerTermBaseCfg):
            raise TypeError(f"Term '{term_name}' cfg is not ManagerTermBaseCfg: {type(term_cfg)}")

        # resolve callable
        if isinstance(term_cfg.func, str):
            term_cfg.func = string_to_callable(term_cfg.func)

        # instantiate class-based terms
        if inspect.isclass(term_cfg.func):
            if not issubclass(term_cfg.func, ManagerTermBase):
                raise ValueError(f"Term '{term_name}' class must inherit from ManagerTermBase: {term_cfg.func}")
            term_cfg.func = term_cfg.func(cfg=term_cfg, env=self._env)

        if not callable(term_cfg.func):
            raise ValueError(f"Term '{term_name}' func is not callable: {term_cfg.func}")

        # Bound callables already account for self; bind exactly what managers pass.
        try:
            inspect.signature(term_cfg.func).bind(self._env, **term_cfg.params)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Term '{term_name}' has invalid parameters: {error}") from error
