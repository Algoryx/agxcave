# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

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


class ObservationManager(ManagerBase):
    """Single-environment observation manager."""

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def __init__(self, cfg: object, env: ManagerBasedEnv) -> None:
        if cfg is None:
            raise ValueError("Observation manager configuration is None.")

        super().__init__(cfg, env)

        # Build per‑group concatenated shapes -----------------------------------
        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = {}
        for g, dims in self._group_obs_term_dim.items():
            if self._group_obs_concatenate[g]:
                total = sum(int(torch.tensor(d).prod()) for d in dims)
                self._group_obs_dim[g] = (total,)
            else:
                self._group_obs_dim[g] = dims

        self._obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] | None = None

    def __str__(self) -> str:
        """Returns: A string representation for the observation manager."""
        msg = f"<ObservationManager> contains {len(self._group_obs_term_names)} groups.\n"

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
            obs_terms = zip(
                self._group_obs_term_names[group_name],
                self._group_obs_term_dim[group_name],
            )
            for index, (name, dims) in enumerate(obs_terms):
                # resolve inputs to simplify prints - remove batch dimension
                tab_dims = tuple(dims[1:])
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
        return self._group_obs_term_names

    @property
    def group_obs_dim(self):  # noqa: D401
        return self._group_obs_dim

    @property
    def group_obs_term_dim(self):  # noqa: D401
        return self._group_obs_term_dim

    @property
    def group_obs_concatenate(self):  # noqa: D401
        return self._group_obs_concatenate

    # ------------------------------------------------------------------
    # manager API
    # ------------------------------------------------------------------

    def compute(self) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Compute and cache observations for **all** groups."""
        self._obs_buffer = {g: self._compute_group(g) for g in self._group_obs_term_names}

        return self._obs_buffer

    def get_active_iterable_terms(self):
        """Return list of (term_name, values) for logging.

        The *env_idx* argument is ignored because AGX Cave supports only one
        simulation instance.  It is kept solely to satisfy the abstract
        interface.
        """
        obs_buffer = self._obs_buffer if self._obs_buffer is not None else self.compute()

        terms: list[tuple[str, list[float]]] = []
        for group_name in self._group_obs_term_names:
            data = obs_buffer[group_name]
            # Concatenated groups are stored as one tensor, other groups as a dict of term tensors.
            if isinstance(data, torch.Tensor):
                idx = 0
                for name, shape in zip(
                    self._group_obs_term_names[group_name],
                    self._group_obs_term_dim[group_name],
                ):
                    length = int(torch.tensor(shape).prod())
                    slice_ = data[0, idx : idx + length]
                    terms.append((f"{group_name}-{name}", slice_.cpu().tolist()))
                    idx += length
            else:
                for name, tensor in data.items():
                    terms.append((f"{group_name}-{name}", tensor[0].cpu().tolist()))
        return terms

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _compute_group(self, group_name: str):
        if group_name not in self._group_obs_term_names:
            raise ValueError(f"Unknown observation group '{group_name}'.")

        group_obs: dict[str, torch.Tensor] = {}
        for term_name, term_cfg in zip(
            self._group_obs_term_names[group_name],
            self._group_obs_term_cfgs[group_name],
        ):
            obs = term_cfg.func(self._env, **term_cfg.params).clone()

            if term_cfg.noise is not None:
                obs = term_cfg.noise.func(obs, term_cfg.noise)

            if term_cfg.clip is not None:
                obs = torch.clamp(obs, *term_cfg.clip)

            group_obs[term_name] = obs

        if self._group_obs_concatenate[group_name]:
            return torch.cat(list(group_obs.values()), dim=-1)
        return group_obs

    # ------------------------------------------------------------------
    # term parsing
    # ------------------------------------------------------------------

    def _prepare_terms(self):
        """
        Populate:
          - self._group_obs_term_names:   dict[group, list of term names]
          - self._group_obs_term_dim:     dict[group, list of term output shapes]
          - self._group_obs_term_cfgs:    dict[group, list of ObservationTermCfg]
          - self._group_obs_concatenate:  dict[group, bool]
        Resolve any SceneEntityCfg in term.params and compute each term’s shape.
        """

        # initialize containers
        self._group_obs_term_names = {}
        self._group_obs_term_dim = {}
        self._group_obs_term_cfgs = {}
        self._group_obs_concatenate = {}
        self._group_obs_term_dtype = {}

        # 1) collect top-level groups (class attrs + instance overrides)
        group_items = self.cfg.items() if isinstance(self.cfg, dict) else self.cfg.__dict__.items()
        for group_name, group_cfg in group_items:
            if group_cfg is None:
                continue
            if not isinstance(group_cfg, ObservationGroupCfg):
                raise TypeError(f"Group '{group_name}' is not ObservationGroupCfg (got {type(group_cfg)}).")

            # prepare per-group lists
            self._group_obs_term_names[group_name] = []
            self._group_obs_term_dim[group_name] = []
            self._group_obs_term_cfgs[group_name] = []
            self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms
            self._group_obs_term_dtype[group_name] = []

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

                try:
                    term_cfg.validate()
                except ValueError as exc:
                    raise ValueError(f"Invalid observation term '{group_name}/{term_name}': {exc}") from exc

                # 3) resolve any SceneEntityCfg in the term params
                for p_name, p_val in term_cfg.params.items():
                    if isinstance(p_val, SceneEntityCfg):
                        # p_val.resolve(self._env.scene)
                        p_val.resolve(self._env.scene)

                # 4) common resolution (noise, clipping, etc.)
                self._resolve_common_term_cfg(f"{group_name}/{term_name}", term_cfg)
                if not group_cfg.enable_corruption:
                    term_cfg.noise = None

                # 5) record the term
                self._group_obs_term_names[group_name].append(term_name)
                self._group_obs_term_cfgs[group_name].append(term_cfg)

                # 6) peek his output shape (strip batch dim)
                sample = term_cfg.func(self._env, **term_cfg.params)
                # For single environment, tensors should not have a batch dimension
                # So we just use the tensor shape as is
                shape = tuple(sample.shape)
                self._group_obs_term_dim[group_name].append(shape)
                if term_cfg.clip is not None:
                    sample = torch.clamp(sample, *term_cfg.clip)
                self._group_obs_term_dtype[group_name].append(sample.detach().cpu().numpy().dtype)

                # 7) reset stateful terms
                if isinstance(term_cfg.func, ManagerTermBase):
                    term_cfg.func.reset()

    # ------------------------------------------------------------------ #
    # observation space helper
    # ------------------------------------------------------------------ #
    @property
    def space(self):
        obs_space = gym.spaces.Dict()
        for g, names in self._group_obs_term_names.items():
            group_dim = self._group_obs_dim[g]
            # Concatenated groups have a single shape tuple, other groups a list of per-term shapes.
            if isinstance(group_dim, tuple):
                obs_space[g] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=group_dim)
            else:
                shapes = self._group_obs_term_dim[g]
                spaces = {}
                for n, s, cfg, dtype in zip(names, shapes, self._group_obs_term_cfgs[g], self._group_obs_term_dtype[g]):
                    if cfg.clip is not None:
                        low, high = cfg.clip
                    elif np.issubdtype(dtype, np.bool_):
                        low, high = 0, 1
                    elif np.issubdtype(dtype, np.integer):
                        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
                    else:
                        low, high = -np.inf, np.inf
                    spaces[n] = gym.spaces.Box(low=low, high=high, shape=s, dtype=dtype)
                obs_space[g] = gym.spaces.Dict(spaces)
        return obs_space
