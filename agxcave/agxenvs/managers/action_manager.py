from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
from prettytable import PrettyTable

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.assets.asset_base import AssetBase


DEFAULT_ACTION_BOUNDS = (-2.0, 2.0)


class ActionAcceptance(IntEnum):
    """Outcome of applying an action through a controller that can reject it."""

    NOT_EVALUATED = -1
    REJECTED = 0
    ACCEPTED = 1


class ActionTerm(ManagerTermBase):
    """
    Base class for an action term in single-env AGX worlds.
    Each term must process raw actions and apply them to simulation assets.
    """

    cfg: ActionTermCfg

    def __init__(self, cfg: ActionTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset: AssetBase = self._env.scene.assets[self.cfg.asset_name]

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Dimension of this term's action."""
        raise NotImplementedError

    @property
    @abstractmethod
    def raw_actions(self) -> torch.Tensor:
        """Return this term's unprocessed actions."""
        raise NotImplementedError

    @property
    def action_names(self) -> Sequence[str] | None:
        """Optional names for each action-space dimension."""
        return None

    @property
    def action_was_accepted(self) -> ActionAcceptance | None:
        """Latest controller acceptance outcome, or ``None`` when unsupported."""
        return None

    @abstractmethod
    def process_actions(self, actions: torch.Tensor) -> None:
        """Called once per env.step: preprocess raw action slice."""
        raise NotImplementedError

    @abstractmethod
    def apply_actions(self) -> None:
        """Called every physics step: apply processed action to sim."""
        raise NotImplementedError


class ActionManager(ManagerBase):
    """
    Simplified single-env ActionManager for AGX.
    Parses ActionTermCfg entries, holds raw/prev action vectors, and
    delegates to each term for processing and application.
    """

    def __init__(self, cfg: object, env: Any):
        if cfg is None:
            raise ValueError("Action manager configuration is None.")
        super().__init__(cfg, env)
        # single-env: action is 1D
        self._action: torch.Tensor
        self._prev_action: torch.Tensor
        # prepare initial buffers (sets _action and _prev_action)
        self.reset()

    def __str__(self) -> str:
        msg = f"<ActionManager> with {len(self._term_names)} terms, total dim={self.total_action_dim}\n"
        table = PrettyTable(["Idx", "Name", "Dim"])
        for idx, name in enumerate(self._term_names):
            table.add_row([idx, name, self._terms[name].action_dim])
        return msg + table.get_string() + "\n"

    @property
    def active_terms(self) -> list[str]:
        return self._term_names

    @property
    def action_term_dim(self) -> Sequence[int]:
        return [term.action_dim for term in self._terms.values()]

    @property
    def total_action_dim(self) -> int:
        return sum(self.action_term_dim)

    @property
    def action(self) -> torch.Tensor:
        return self._action

    @property
    def prev_action(self) -> torch.Tensor:
        return self._prev_action

    @property
    def action_was_accepted(self) -> ActionAcceptance:
        outcomes = [term.action_was_accepted for term in self._terms.values()]
        outcomes = [outcome for outcome in outcomes if outcome is not None]
        if not outcomes:
            return ActionAcceptance.NOT_EVALUATED
        if ActionAcceptance.REJECTED in outcomes:
            return ActionAcceptance.REJECTED
        if all(outcome == ActionAcceptance.ACCEPTED for outcome in outcomes):
            return ActionAcceptance.ACCEPTED
        return ActionAcceptance.NOT_EVALUATED

    @property
    def space(self) -> gym.spaces.Box:
        low, high = self._action_space_bounds()
        return gym.spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )

    def _action_space_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lows = []
        highs = []
        for name, term in self._terms.items():
            term_lows, term_highs = self._expand_action_bounds(name, term)
            lows.extend(term_lows)
            highs.extend(term_highs)
        return np.asarray(lows, dtype=np.float32), np.asarray(highs, dtype=np.float32)

    def _expand_action_bounds(self, term_name: str, term: ActionTerm) -> tuple[list[float], list[float]]:
        bounds = term.cfg.action_bounds
        if isinstance(bounds, Mapping):
            names = term.action_names
            # Named action_bounds are only valid when each action dimension maps one-to-one to
            # an action name. For example, BinaryJointAction has action_dim=1 but can control
            # multiple joints from that single open/close command, so joint-name bounds would be
            # ambiguous. This also protects future ActionTerm implementations with non-one-to-one mappings.
            if names is None or len(names) != term.action_dim:
                raise ValueError(
                    f"Action term '{term_name}' does not support named action_bounds because its "
                    "action dimensions do not map one-to-one to action_names."
                )
            unknown_names = sorted(set(bounds) - set(names))
            if unknown_names:
                raise ValueError(
                    f"Action term '{term_name}' action_bounds contains unknown names: {unknown_names}. "
                    f"Known names: {list(names)}."
                )

            pairs = [bounds.get(name, DEFAULT_ACTION_BOUNDS) for name in names]
            labels = [f"action_bounds[{name!r}]" for name in names]
        else:
            pairs = [bounds] * term.action_dim
            labels = ["action_bounds"] * term.action_dim

        lows = []
        highs = []
        for pair, label in zip(pairs, labels):
            low, high = self._validate_action_bound_pair(pair, term_name, label)
            lows.append(low)
            highs.append(high)
        return lows, highs

    @staticmethod
    def _validate_action_bound_pair(pair: Sequence[float], term_name: str, label: str) -> tuple[float, float]:
        low, high = pair
        low = float(low)
        high = float(high)
        if low > high:
            raise ValueError(f"Action term '{term_name}' {label} must satisfy low <= high")
        return low, high

    def reset(self) -> dict[str, float]:
        """
        Clear action buffers and return empty log.
        """
        dim = self.total_action_dim
        self._prev_action = torch.zeros((dim,), device=self.device)
        self._action = torch.zeros((dim,), device=self.device)
        # reset each term (if they have state)
        for term in self._terms.values():
            if hasattr(term, "reset"):
                term.reset()
        return {}

    def process_action(self, action: torch.Tensor) -> None:
        """
        Called once per env.step. 'action' shape: (total_dim,) or (1, total_dim).
        """
        # flatten batch if needed
        a = action.flatten().to(self.device)
        if a.numel() != self.total_action_dim:
            raise ValueError(f"Invalid action length: {a.numel()}, expected {self.total_action_dim}")
        # store prev
        self._prev_action.copy_(self._action)
        self._action.copy_(a)
        # split and dispatch
        idx = 0
        for term in self._terms.values():
            d = term.action_dim
            slice_ = a[idx : idx + d]
            term.process_actions(slice_)
            idx += d

    def apply_action(self) -> None:
        """
        Called every physics step: tell each term to apply its action.
        """
        for term in self._terms.values():
            term.apply_actions()

    def get_active_iterable_terms(self) -> Sequence[tuple[str, Sequence[float]]]:
        """
        Return a list of (term_name, [values...]) for logging/debug.
        """
        terms = []
        idx = 0
        for name, term in self._terms.items():
            d = term.action_dim
            vals = self._action[idx : idx + d].cpu().tolist()
            terms.append((name, vals))
            idx += d
        return terms

    def get_term(self, name: str) -> ActionTerm:
        """Returns the action term with the specified name.

        Args:
            name: The name of the action term.

        Returns:
            The action term with the specified name.
        """
        return self._terms[name]

    def _prepare_terms(self):
        """Instantiate action terms from the cfg.

        Works for plain attrs on the *instance* **and/or** on the *class* –
        exactly the pattern Isaac Lab uses for its scene loader.
        """
        self._term_names: list[str] = []
        self._terms: dict[str, ActionTerm] = {}

        # 1. collect attributes
        cfg_items: dict[str, object] = {k: v for k, v in vars(self.cfg.__class__).items() if not k.startswith("__")}
        cfg_items.update(self.cfg.__dict__)  # instance overrides

        # 2. instantiate terms
        for name, term_cfg in cfg_items.items():
            if term_cfg is None or callable(term_cfg):  # ← NEW guard
                continue
            if not isinstance(term_cfg, ActionTermCfg):
                raise TypeError(f"Config entry '{name}' is not an ActionTermCfg (got {type(term_cfg)})")

            term: ActionTerm = term_cfg.class_type(term_cfg, self._env)
            if not isinstance(term, ActionTerm):
                raise TypeError(f"'{name}' did not return an ActionTerm")

            self._term_names.append(name)
            self._terms[name] = term
