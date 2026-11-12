# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import torch
import numpy as np
import gymnasium as gym
from prettytable import PrettyTable


from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class ObservationHistory:
    """Own samples and return separate tensors in oldest-to-newest order, including current."""

    def __init__(self, num_steps: int = 1, flatten: bool = True):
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
    def data(self) -> torch.Tensor:
        if self.num_steps == 1:
            return self._buffer[-1].clone()
        history = torch.stack(tuple(self._buffer), dim=1)
        return history.flatten(start_dim=1) if self.flatten else history


@dataclass
class _ObservationTerm:
    """A resolved term and its runtime metadata, populated during manager preparation."""

    cfg: ObservationTermCfg
    history: ObservationHistory
    shape: tuple[int, ...] = field(init=False)
    dtype: torch.dtype = field(init=False)

    def compute(self, env: ManagerBasedEnv) -> torch.Tensor:
        obs = self.cfg.func(env, **self.cfg.params).clone()
        if self.cfg.noise is not None:
            obs = self.cfg.noise.func(obs, self.cfg.noise)
        return obs

    def reset_state(self) -> None:
        if isinstance(self.cfg.func, ManagerTermBase):
            self.cfg.func.reset()

    def initialize_history(self, env: ManagerBasedEnv) -> torch.Tensor:
        obs = self.compute(env)
        self.history.reset(obs)
        return obs

    def update(self, env: ManagerBasedEnv) -> torch.Tensor:
        obs = self.compute(env)
        self.history.append(obs)
        return obs


class ObservationManager(ManagerBase):
    """Single-environment observation manager."""

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def __init__(self, cfg: object, env: ManagerBasedEnv) -> None:
        if cfg is None:
            raise ValueError("Observation manager configuration is None.")

        self._terms: dict[str, dict[str, _ObservationTerm]] = {}
        self._group_obs_concatenate: dict[str, bool] = {}
        self._current_obs: dict[str, dict[str, torch.Tensor]] = {}
        super().__init__(cfg, env)

        # Build per‑group concatenated shapes -----------------------------------
        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = {}
        for g, terms in self._terms.items():
            dims = [term.shape for term in terms.values()]
            if self._group_obs_concatenate[g]:
                if any(d[:-1] != dims[0][:-1] for d in dims):
                    raise ValueError(
                        f"Group '{g}' has incompatible observation shapes {dims}; "
                        "flatten histories or set concatenate_terms=False."
                    )
                self._group_obs_dim[g] = (*dims[0][1:-1], sum(d[-1] for d in dims))
            else:
                self._group_obs_dim[g] = dims

        self._obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            g: self._get_group_observation(g) for g in self._terms
        }

    def __str__(self) -> str:
        """Returns: A string representation for the observation manager."""
        msg = f"<ObservationManager> contains {len(self._terms)} groups.\n"

        # add info for each group
        for group_name, group_dim in self._group_obs_dim.items():
            # create table for term information
            table = PrettyTable()
            title = f"Active Observation Terms in Group: '{group_name}'"
            if self._group_obs_concatenate[group_name]:
                title += f" (shape: {group_dim})"
            table.title = title
            table.field_names = ["Index", "Name", "Shape"]
            # set alignment of table columns
            table.align["Name"] = "l"
            # add info for each term
            for index, (name, term) in enumerate(self._terms[group_name].items()):
                # resolve inputs to simplify prints - remove batch dimension
                tab_dims = term.shape[1:]
                # add row
                table.add_row([index, name, tab_dims])
            # convert table to string
            msg += table.get_string()
            msg += "\n"

        return msg

    # ------------------------------------------------------------------
    # public properties
    # ------------------------------------------------------------------

    @property
    def active_terms(self) -> dict[str, list[str]]:  # noqa: D401
        return {group: list(terms) for group, terms in self._terms.items()}

    @property
    def group_obs_dim(self):  # noqa: D401
        return self._group_obs_dim

    @property
    def group_obs_term_dim(self) -> dict[str, list[tuple[int, ...]]]:
        return {group: [term.shape for term in terms.values()] for group, terms in self._terms.items()}

    @property
    def group_obs_concatenate(self):  # noqa: D401
        return self._group_obs_concatenate

    @property
    def group_obs_history_length(self) -> dict[str, dict[str, int]]:
        """Sample counts per term, including current; one preserves the original shape."""
        return {
            group: {name: term.history.num_steps for name, term in terms.items()}
            for group, terms in self._terms.items()
        }

    @property
    def observations(self) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Latest observations, without computing terms or advancing history."""
        return self._obs_buffer

    # ------------------------------------------------------------------
    # manager API
    # ------------------------------------------------------------------

    def reset(self) -> dict[str, float]:
        """Reset terms and fill histories with the first processed episode observations."""
        for terms in self._terms.values():
            for term in terms.values():
                term.reset_state()
        for group_name, terms in self._terms.items():
            self._current_obs[group_name] = {name: term.initialize_history(self._env) for name, term in terms.items()}
        self._obs_buffer = {g: self._get_group_observation(g) for g in self._terms}
        return {}

    def compute(self) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Compute each term once and append one sample per history for this step."""
        self._obs_buffer = {g: self._compute_group(g) for g in self._terms}
        return self._obs_buffer

    def get_active_iterable_terms(self):
        """Return list of (term_name, values) for logging.

        The *env_idx* argument is ignored because AGX Cave supports only one
        simulation instance.  It is kept solely to satisfy the abstract
        interface.
        """
        terms: list[tuple[str, list[float]]] = []
        for group_name in self._terms:
            for name, tensor in self._current_obs[group_name].items():
                terms.append((f"{group_name}-{name}", tensor[0].reshape(-1).cpu().tolist()))
        return terms

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _compute_group(self, group_name: str):
        self._current_obs[group_name] = {name: term.update(self._env) for name, term in self._terms[group_name].items()}
        return self._get_group_observation(group_name)

    def _get_group_observation(self, group_name: str):
        group_obs = {name: term.history.data for name, term in self._terms[group_name].items()}
        if self._group_obs_concatenate[group_name]:
            return torch.cat(tuple(group_obs.values()), dim=-1)
        return group_obs

    # ------------------------------------------------------------------
    # term parsing
    # ------------------------------------------------------------------

    def _prepare_terms(self):
        """Discover terms, resolve scene references, and initialize runtime records."""

        # 1) collect top-level groups (class attrs + instance overrides)
        group_items = self.cfg.items() if isinstance(self.cfg, dict) else self.cfg.__dict__.items()
        for group_name, group_cfg in group_items:
            if group_cfg is None:
                continue
            if not isinstance(group_cfg, ObservationGroupCfg):
                raise TypeError(f"Group '{group_name}' is not ObservationGroupCfg (got {type(group_cfg)}).")

            # prepare the group's runtime terms and concatenation setting
            self._terms[group_name] = {}
            self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms
            self._current_obs[group_name] = {}

            # 2) gather all term configs (merge class & instance attrs)
            cls_items = {k: v for k, v in vars(group_cfg.__class__).items() if not k.startswith("__")}
            inst_items = group_cfg.__dict__
            term_items = {**cls_items, **inst_items}.items()

            for term_name, term_cfg in term_items:
                # skip group-level settings
                if term_name in {"enable_corruption", "concatenate_terms"}:
                    continue
                if term_cfg is None or callable(term_cfg):  # ← NEW guard
                    continue
                if not isinstance(term_cfg, ObservationTermCfg):
                    raise TypeError(
                        f"Term '{group_name}/{term_name}' is not ObservationTermCfg (got {type(term_cfg)})."
                    )

                # 3) resolve any SceneEntityCfg in the term params
                for p_name, p_val in term_cfg.params.items():
                    if isinstance(p_val, SceneEntityCfg):
                        # p_val.resolve(self._env.scene)
                        p_val.resolve(self._env.scene)

                # 4) common resolution (noise, clipping, etc.)
                self._resolve_common_term_cfg(f"{group_name}/{term_name}", term_cfg)
                if not group_cfg.enable_corruption:
                    term_cfg.noise = None
                term = _ObservationTerm(term_cfg, ObservationHistory(term_cfg.num_steps, term_cfg.flatten_history))

                # Derive metadata from the same processed sample used to fill history.
                sample = term.initialize_history(self._env)
                term.shape = tuple(term.history.data.shape)
                term.dtype = sample.dtype
                self._terms[group_name][term_name] = term
                self._current_obs[group_name][term_name] = sample

    # ------------------------------------------------------------------ #
    # observation space helper
    # ------------------------------------------------------------------ #
    @property
    def space(self):
        obs_space = gym.spaces.Dict()
        for g, terms in self._terms.items():
            group_dim = self._group_obs_dim[g]
            # Concatenated groups have a single shape tuple, other groups a list of per-term shapes.
            if isinstance(group_dim, tuple):
                dtype = next(iter(terms.values())).dtype
                for term in terms.values():
                    dtype = torch.promote_types(dtype, term.dtype)
                obs_space[g] = self._make_space(group_dim, dtype)
            else:
                obs_space[g] = gym.spaces.Dict(
                    {name: self._make_space(term.shape[1:], term.dtype) for name, term in terms.items()}
                )
        return obs_space

    @staticmethod
    def _make_space(shape: tuple[int, ...], dtype: torch.dtype) -> gym.spaces.Box:
        numpy_dtype = torch.empty((), dtype=dtype).numpy().dtype
        if np.issubdtype(numpy_dtype, np.floating):
            low, high = -np.inf, np.inf
        elif np.issubdtype(numpy_dtype, np.bool_):
            low, high = 0, 1
        else:
            limits = np.iinfo(numpy_dtype)
            low, high = limits.min, limits.max
        return gym.spaces.Box(low=low, high=high, shape=shape, dtype=numpy_dtype)
