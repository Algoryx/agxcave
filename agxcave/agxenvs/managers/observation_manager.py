"""Observation computation, history buffering, and group assembly."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
import torch
from prettytable import PrettyTable

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


type GroupObservation = torch.Tensor | dict[str, torch.Tensor]


class ObservationHistory:
    """Own samples and return separate tensors in oldest-to-newest order, including current."""

    def __init__(self, num_steps: int = 1, flatten: bool = True) -> None:
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        self.num_steps = num_steps
        self.flatten = flatten
        self._buffer: deque[torch.Tensor] = deque(maxlen=num_steps)

    def reset(self, obs: torch.Tensor) -> None:
        self._buffer.clear()
        self._buffer.extend(obs.detach().clone() for _ in range(self.num_steps))

    def append(self, obs: torch.Tensor) -> None:
        self._buffer.append(obs.detach().clone())

    @property
    def latest(self) -> torch.Tensor:
        """Latest sample, without the history dimension."""
        # Callers own the returned tensor and cannot mutate the stored sample.
        return self._buffer[-1].clone()

    @property
    def data(self) -> torch.Tensor:
        if self.num_steps == 1:
            return self.latest
        history = torch.stack(tuple(self._buffer), dim=1)
        return history.flatten(start_dim=1) if self.flatten else history


@dataclass
class _ObservationTerm:
    """A resolved term with initialized history and complete runtime metadata."""

    cfg: ObservationTermCfg
    history: ObservationHistory
    shape: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def create(cls, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> _ObservationTerm:
        history = ObservationHistory(cfg.num_steps, cfg.flatten_history)
        sample = cls._compute_sample(cfg, env)
        history.reset(sample)
        # Infer metadata without assembling another copy of the history tensor.
        shape = tuple(sample.shape)
        if history.num_steps > 1:
            if history.flatten:
                shape = (shape[0], history.num_steps * prod(shape[1:]))
            else:
                shape = (shape[0], history.num_steps, *shape[1:])
        return cls(cfg=cfg, history=history, shape=shape, dtype=sample.dtype)

    def compute(self, env: ManagerBasedEnv) -> torch.Tensor:
        return self._compute_sample(self.cfg, env)

    @staticmethod
    def _compute_sample(cfg: ObservationTermCfg, env: ManagerBasedEnv) -> torch.Tensor:
        obs = cfg.func(env, **cfg.params).clone()
        if cfg.noise is not None:
            obs = cfg.noise.func(obs, cfg.noise)
        if cfg.clip is not None:
            obs = torch.clamp(obs, *cfg.clip)
        return obs

    def reset_state(self) -> None:
        if isinstance(self.cfg.func, ManagerTermBase):
            self.cfg.func.reset()

    def initialize_history(self, env: ManagerBasedEnv) -> None:
        self.history.reset(self.compute(env))

    def update(self, env: ManagerBasedEnv) -> None:
        self.history.append(self.compute(env))


class ObservationManager(ManagerBase):
    """Single-environment observation manager."""

    def __init__(self, cfg: object, env: ManagerBasedEnv) -> None:
        if cfg is None:
            raise ValueError("Observation manager configuration is None.")

        self._terms: dict[str, dict[str, _ObservationTerm]] = {}
        self._group_obs_concatenate: dict[str, bool] = {}
        super().__init__(cfg, env)

        # Concatenated group dimensions omit batch; dictionary groups retain full term shapes.
        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = {}
        for group_name, terms in self._terms.items():
            shapes = [term.shape for term in terms.values()]
            if self._group_obs_concatenate[group_name]:
                first_shape = shapes[0]
                if any(shape[:-1] != first_shape[:-1] for shape in shapes[1:]):
                    raise ValueError(
                        f"Group '{group_name}' has incompatible observation shapes {shapes}; "
                        "flatten histories or set concatenate_terms=False."
                    )
                self._group_obs_dim[group_name] = (*first_shape[1:-1], sum(shape[-1] for shape in shapes))
            else:
                self._group_obs_dim[group_name] = shapes

        self._obs_buffer: dict[str, GroupObservation] = {
            group_name: self._get_group_observation(group_name) for group_name in self._terms
        }

    def __str__(self) -> str:
        """Describe active groups and their term shapes without the batch dimension."""
        msg = f"<ObservationManager> contains {len(self._terms)} groups.\n"

        for group_name, group_shape in self._group_obs_dim.items():
            table = PrettyTable()
            title = f"Active Observation Terms in Group: '{group_name}'"
            if self._group_obs_concatenate[group_name]:
                title += f" (shape: {group_shape})"
            table.title = title
            table.field_names = ["Index", "Name", "Shape"]
            table.align["Name"] = "l"
            for index, (term_name, term) in enumerate(self._terms[group_name].items()):
                shape = term.shape[1:]
                table.add_row([index, term_name, shape])
            msg += table.get_string()
            msg += "\n"

        return msg

    @property
    def active_terms(self) -> dict[str, list[str]]:
        return {group_name: list(terms) for group_name, terms in self._terms.items()}

    @property
    def group_obs_dim(self) -> dict[str, tuple[int, ...] | list[tuple[int, ...]]]:
        return self._group_obs_dim

    @property
    def group_obs_term_dim(self) -> dict[str, list[tuple[int, ...]]]:
        return {group_name: [term.shape for term in terms.values()] for group_name, terms in self._terms.items()}

    @property
    def group_obs_concatenate(self) -> dict[str, bool]:
        return self._group_obs_concatenate

    @property
    def group_obs_history_length(self) -> dict[str, dict[str, int]]:
        """Sample counts per term, including current; one preserves the original shape."""
        return {
            group_name: {term_name: term.history.num_steps for term_name, term in terms.items()}
            for group_name, terms in self._terms.items()
        }

    @property
    def observations(self) -> dict[str, GroupObservation]:
        """Latest observations, without computing terms or advancing history."""
        return self._obs_buffer

    def reset(self) -> dict[str, float]:
        """Reset terms and fill histories with the first processed episode observations."""
        # Terms can depend on other terms' state: reset every group before sampling any.
        for terms in self._terms.values():
            for term in terms.values():
                term.reset_state()
        for terms in self._terms.values():
            for term in terms.values():
                term.initialize_history(self._env)
        self._obs_buffer = {group_name: self._get_group_observation(group_name) for group_name in self._terms}
        return {}

    def compute(self) -> dict[str, GroupObservation]:
        """Compute each term once and append one sample per history for this step."""
        self._obs_buffer = {group_name: self._compute_group(group_name) for group_name in self._terms}
        return self._obs_buffer

    def get_active_iterable_terms(self) -> list[tuple[str, list[float]]]:
        """Return only the latest samples for logging, without computing or advancing history."""
        return [
            (f"{group_name}-{term_name}", term.history.latest[0].reshape(-1).cpu().tolist())
            for group_name, terms in self._terms.items()
            for term_name, term in terms.items()
        ]

    def get_term_cfg(self, group_name: str, term_name: str) -> ObservationTermCfg:
        """Return the resolved configuration for an active observation term."""
        return self._terms[group_name][term_name].cfg

    def _compute_group(self, group_name: str) -> GroupObservation:
        for term in self._terms[group_name].values():
            term.update(self._env)
        return self._get_group_observation(group_name)

    def _get_group_observation(self, group_name: str) -> GroupObservation:
        group_obs = {term_name: term.history.data for term_name, term in self._terms[group_name].items()}
        if self._group_obs_concatenate[group_name]:
            return torch.cat(tuple(group_obs.values()), dim=-1)
        return group_obs

    def _prepare_terms(self) -> None:
        """Discover terms, resolve scene references, and initialize runtime records."""

        # Collect top-level groups from class attributes and instance overrides.
        group_items = self.cfg.items() if isinstance(self.cfg, dict) else self.cfg.__dict__.items()
        for group_name, group_cfg in group_items:
            if group_cfg is None:
                continue
            if not isinstance(group_cfg, ObservationGroupCfg):
                raise TypeError(f"Group '{group_name}' is not ObservationGroupCfg (got {type(group_cfg)}).")

            self._terms[group_name] = {}
            self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms

            # Merge class attributes with instance overrides for term discovery.
            class_items = {
                name: value for name, value in vars(group_cfg.__class__).items() if not name.startswith("__")
            }
            instance_items = group_cfg.__dict__
            term_items = {**class_items, **instance_items}.items()

            for term_name, term_cfg in term_items:
                # Skip group settings, disabled terms, and configuration methods.
                if term_name in {"enable_corruption", "concatenate_terms", "num_steps", "flatten_history"}:
                    continue
                if term_cfg is None or callable(term_cfg):
                    continue
                if not isinstance(term_cfg, ObservationTermCfg):
                    raise TypeError(
                        f"Term '{group_name}/{term_name}' is not ObservationTermCfg (got {type(term_cfg)})."
                    )

                # Group overrides resolve on the manager's copied config before validation.
                if group_cfg.num_steps is not None:
                    term_cfg.num_steps = group_cfg.num_steps
                if group_cfg.flatten_history is not None:
                    term_cfg.flatten_history = group_cfg.flatten_history

                try:
                    term_cfg.validate()
                except ValueError as exc:
                    raise ValueError(f"Invalid observation term '{group_name}/{term_name}': {exc}") from exc

                for value in term_cfg.params.values():
                    if isinstance(value, SceneEntityCfg):
                        value.resolve(self._env.scene)

                # Resolve the callable, instantiate stateful terms, and validate call parameters.
                self._resolve_common_term_cfg(f"{group_name}/{term_name}", term_cfg)
                if not group_cfg.enable_corruption:
                    term_cfg.noise = None
                self._terms[group_name][term_name] = _ObservationTerm.create(term_cfg, self._env)

            if not self._terms[group_name]:
                raise ValueError(
                    f"Observation group '{group_name}' has no active terms. "
                    "Disable the group with None or configure at least one term."
                )

    @property
    def space(self) -> gym.spaces.Dict:
        obs_space = gym.spaces.Dict()
        for group_name, terms in self._terms.items():
            group_shape = self._group_obs_dim[group_name]
            # Concatenated groups have a single shape tuple, other groups a list of per-term shapes.
            if isinstance(group_shape, tuple):
                dtype = next(iter(terms.values())).dtype
                for term in terms.values():
                    dtype = torch.promote_types(dtype, term.dtype)
                obs_space[group_name] = self._make_space(group_shape, dtype)
            else:
                obs_space[group_name] = gym.spaces.Dict(
                    {
                        term_name: self._make_space(term.shape[1:], term.dtype, term.cfg.clip)
                        for term_name, term in terms.items()
                    }
                )
        return obs_space

    @staticmethod
    def _make_space(
        shape: tuple[int, ...], dtype: torch.dtype, clip: tuple[float, float] | None = None
    ) -> gym.spaces.Box:
        numpy_dtype = torch.empty((), dtype=dtype).numpy().dtype
        if clip is not None:
            low, high = clip
        elif np.issubdtype(numpy_dtype, np.floating):
            low, high = -np.inf, np.inf
        elif np.issubdtype(numpy_dtype, np.bool_):
            low, high = 0, 1
        else:
            limits = np.iinfo(numpy_dtype)
            low, high = limits.min, limits.max
        return gym.spaces.Box(low=low, high=high, shape=shape, dtype=numpy_dtype)
