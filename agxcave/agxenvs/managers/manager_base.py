# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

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
    """Base class for all AGX managers (actions, observations, rewards, events, terminations)."""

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
        """Reset the manager state; return logging info."""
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

    def _resolve_common_term_cfg(self, term_name: str, term_cfg: ManagerTermBaseCfg, min_argc: int = 1):
        """
        Common validation/resolution for a single term config.
        Converts string->callable, instantiates classes, checks signature.
        """
        # validate config type
        if not isinstance(term_cfg, ManagerTermBaseCfg):
            raise TypeError(f"Term '{term_name}' cfg is not ManagerTermBaseCfg: {type(term_cfg)}")

        # resolve callable
        if isinstance(term_cfg.func, str):
            term_cfg.func = string_to_callable(term_cfg.func)

        # instantiate class-based terms
        if inspect.isclass(term_cfg.func) and issubclass(term_cfg.func, ManagerTermBase):
            term_cfg.func = term_cfg.func(cfg=term_cfg, env=self._env)

        if not callable(term_cfg.func):
            raise ValueError(f"Term '{term_name}' func is not callable: {term_cfg.func}")

        # check parameters match function signature
        sig = inspect.signature(term_cfg.func)
        params = list(term_cfg.params.keys())
        args = list(sig.parameters.keys())

        # For class-based terms, the 'env' is already passed during instantiation
        # and doesn't need to be in params when calling the __call__ method
        if isinstance(term_cfg.func, ManagerTermBase):
            # For class instances, we check the __call__ method signature
            sig = inspect.signature(term_cfg.func.__call__)
            args = list(sig.parameters.keys())
            # Skip 'self' and 'env' for class-based terms
            expected = args[2:]  # Skip 'self' and 'env'
        else:
            # For function-based terms, skip the first arg (env)
            expected = args[min_argc:]

        missing = (
            set(expected) - set(params) - {k for k in args if sig.parameters[k].default is not inspect.Parameter.empty}
        )
        if missing:
            raise ValueError(f"Term '{term_name}' missing params: {missing}, signature expects {expected}")
