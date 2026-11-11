# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast
import torch
import numpy as np
import gymnasium as gym
from prettytable import PrettyTable


from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class _ObservationHistory:
    """Bounded per-term ring; retain samples independently of callers' tensor storage."""

    def __init__(self, length: int, flatten: bool, sample: torch.Tensor):
        self.length = length
        self.flatten = flatten
        self.shape = sample.shape
        self.dtype = sample.dtype
        self.device = sample.device
        self._data: torch.Tensor | None = None
        self._next = 0

    def clear(self) -> None:
        self._data = None
        self._next = 0

    @property
    def latest(self) -> torch.Tensor | None:
        if self._data is None:
            return None
        return self._data[:, (self._next - 1) % self.length].clone()

    def compute(self, sample: torch.Tensor | None, append: bool) -> torch.Tensor:
        data = self._data
        if sample is not None:
            if sample.shape != self.shape or sample.dtype != self.dtype or sample.device != self.device:
                raise ValueError("A history term must keep its construction-time shape, dtype and device.")
            if data is None:
                data = sample.detach().unsqueeze(1).expand(1, self.length, *sample.shape[1:]).clone()
            else:
                data[:, self._next].copy_(sample.detach())
            if append:
                self._data = data
                self._next = (self._next + 1) % self.length
        if data is None:
            raise RuntimeError("History needs an initial observation.")
        # A pre-start read uses a temporary repeat-filled tensor, without recording it.
        ordered = torch.cat((data[:, self._next :], data[:, : self._next]), dim=1)
        return ordered.reshape(1, -1) if self.flatten else ordered


class ObservationManager(ManagerBase):
    """Single-environment observation manager."""

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def __init__(self, cfg: object, env: ManagerBasedEnv) -> None:
        if cfg is None:
            raise ValueError("Observation manager configuration is None.")

        self._history_dt: float | None = None
        self._history_timestamp: float | None = None
        self._history_buffers: dict[str, dict[str, _ObservationHistory]] = {}
        self._current_obs: dict[str, dict[str, torch.Tensor]] = {}
        super().__init__(cfg, env)

        # Build per‑group concatenated shapes -----------------------------------
        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = {}
        for g, dims in self._group_obs_term_dim.items():
            if self._group_obs_concatenate[g]:
                if self._history_buffers[g]:
                    if any(d[:-1] != dims[0][:-1] for d in dims):
                        raise ValueError(
                            f"Group '{g}' has incompatible history shapes {dims}; "
                            "flatten all terms or set concatenate_terms=False."
                        )
                    self._group_obs_dim[g] = (*dims[0][1:-1], sum(d[-1] for d in dims))
                else:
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

    @property
    def group_obs_history_length(self) -> dict[str, dict[str, int]]:
        """Resolved sample counts per term (zero means disabled), including current."""
        return {
            group: {
                name: self._history_buffers[group][name].length if name in self._history_buffers[group] else 0
                for name in names
            }
            for group, names in self._group_obs_term_names.items()
        }

    # ------------------------------------------------------------------
    # manager API
    # ------------------------------------------------------------------

    def reset(self) -> dict[str, float]:
        """Clear episode history and reset stateful observation terms."""
        for buffers in self._history_buffers.values():
            for history in buffers.values():
                history.clear()
        for configs in self._group_obs_term_cfgs.values():
            for cfg in configs:
                if isinstance(cfg.func, ManagerTermBase):
                    cfg.func.reset()
        self._history_timestamp = None
        self._obs_buffer = None
        self._current_obs.clear()
        return {}

    def compute(self, *, update_history: bool = False) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Compute all groups; optionally record a sample when a control interval has elapsed.

        Reads do not change stored history or resample its noise. Initial reads before
        recording return temporary repeat-filled history. History-disabled terms retain
        their existing recomputation behavior.
        """
        timestamp: float | None = None
        append = False
        if update_history and self._history_dt is not None:
            timestamp = cast(float, self._env.sim.getTimeStamp())
            if not math.isfinite(timestamp):
                raise ValueError("Observation history requires a finite simulation timestamp.")
            if self._history_timestamp is None:
                append = True
            else:
                elapsed = timestamp - self._history_timestamp
                if elapsed < 0:
                    raise ValueError("Simulation time moved backwards; reset the observation manager first.")
                # Use timestamp precision rather than a fixed absolute tolerance:
                # a fixed tolerance can accept duplicate/early samples for tiny dt.
                tolerance = 2 * max(math.ulp(timestamp), math.ulp(self._history_timestamp))
                append = elapsed > 0 and (
                    elapsed >= self._history_dt
                    or math.isclose(elapsed, self._history_dt, rel_tol=1e-9, abs_tol=tolerance)
                )
        self._obs_buffer = {g: self._compute_group(g, append) for g in self._group_obs_term_names}
        if append:
            self._history_timestamp = timestamp

        return self._obs_buffer

    def get_active_iterable_terms(self):
        """Return list of (term_name, values) for logging.

        The *env_idx* argument is ignored because AGX Cave supports only one
        simulation instance.  It is kept solely to satisfy the abstract
        interface.
        """
        if self._obs_buffer is None:
            self.compute()

        terms: list[tuple[str, list[float]]] = []
        for group_name in self._group_obs_term_names:
            for name, tensor in self._current_obs[group_name].items():
                terms.append((f"{group_name}-{name}", tensor[0].reshape(-1).cpu().tolist()))
        return terms

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _compute_group(self, group_name: str, append_history: bool = False):
        if group_name not in self._group_obs_term_names:
            raise ValueError(f"Unknown observation group '{group_name}'.")

        group_obs: dict[str, torch.Tensor] = {}
        current_obs: dict[str, torch.Tensor] = {}
        for term_name, term_cfg in zip(
            self._group_obs_term_names[group_name],
            self._group_obs_term_cfgs[group_name],
        ):
            history = self._history_buffers[group_name].get(term_name)
            obs = history.latest if history is not None else None
            sample = None
            if history is None or append_history or obs is None:
                obs = term_cfg.func(self._env, **term_cfg.params).clone()
                if term_cfg.noise is not None:
                    obs = term_cfg.noise.func(obs, term_cfg.noise)
                sample = obs
            current_obs[term_name] = obs.detach().clone() if history is not None else obs
            group_obs[term_name] = history.compute(sample, append_history) if history is not None else obs

        self._current_obs[group_name] = current_obs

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
        self._group_obs_term_dtype: dict[str, list[torch.dtype]] = {}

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
            self._history_buffers[group_name] = {}
            if group_cfg.history_duration is not None:
                self._history_length(group_cfg.history_duration)

            # 2) gather all term configs (merge class & instance attrs)
            cls_items = {k: v for k, v in vars(group_cfg.__class__).items() if not k.startswith("__")}
            inst_items = group_cfg.__dict__
            term_items = {**cls_items, **inst_items}.items()

            for term_name, term_cfg in term_items:
                # skip group-level settings
                if term_name in {"enable_corruption", "concatenate_terms", "history_duration", "flatten_history_dim"}:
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
                if group_cfg.history_duration is not None:
                    term_cfg.history_duration = group_cfg.history_duration
                    term_cfg.flatten_history_dim = group_cfg.flatten_history_dim
                history_length = self._history_length(term_cfg.history_duration)

                # 5) record the term
                self._group_obs_term_names[group_name].append(term_name)
                self._group_obs_term_cfgs[group_name].append(term_cfg)

                # 6) peek his output shape (strip batch dim)
                sample = term_cfg.func(self._env, **term_cfg.params)
                # For single environment, tensors should not have a batch dimension
                # So we just use the tensor shape as is
                shape = tuple(sample.shape)
                if history_length:
                    if len(shape) < 2 or shape[0] != 1:
                        raise ValueError(
                            f"History term '{group_name}/{term_name}' must return (1, *features), got {shape}. "
                            "Represent a scalar as (1, 1)."
                        )
                    self._history_buffers[group_name][term_name] = _ObservationHistory(
                        history_length, term_cfg.flatten_history_dim, sample
                    )
                    shape = (
                        (1, history_length * math.prod(shape[1:]))
                        if term_cfg.flatten_history_dim
                        else (1, history_length, *shape[1:])
                    )
                self._group_obs_term_dim[group_name].append(shape)
                self._group_obs_term_dtype[group_name].append(sample.dtype)

                # 7) reset stateful terms
                if isinstance(term_cfg.func, ManagerTermBase):
                    term_cfg.func.reset()

    def _history_length(self, duration: float) -> int:
        if isinstance(duration, bool) or not math.isfinite(duration) or duration < 0:
            raise ValueError("history_duration must be finite and non-negative, in seconds.")
        if duration == 0:
            return 0
        dt = self._env.step_dt
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Observation history requires a finite, positive step_dt.")
        self._history_dt = dt
        intervals = duration / dt
        if not math.isfinite(intervals):
            raise ValueError("history_duration / step_dt must be finite.")
        nearest = round(intervals)
        # Avoid an extra slot when a mathematically integral ratio rounds slightly upward.
        if nearest > 0 and math.isclose(intervals, nearest, rel_tol=1e-12, abs_tol=0.0):
            intervals = float(nearest)
        # A positive duration always needs at least two samples, even if the
        # ratio underflows to zero for extreme (but finite) configurations.
        return max(1, math.ceil(intervals)) + 1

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
                dtype = torch.float32
                if self._history_buffers[g]:
                    dtype = self._group_obs_term_dtype[g][0]
                    for term_dtype in self._group_obs_term_dtype[g][1:]:
                        dtype = torch.promote_types(dtype, term_dtype)
                obs_space[g] = self._make_space(group_dim, dtype)
            else:
                shapes = self._group_obs_term_dim[g]
                obs_space[g] = gym.spaces.Dict(
                    {
                        n: self._make_space(
                            s, self._group_obs_term_dtype[g][i] if n in self._history_buffers[g] else torch.float32
                        )
                        for i, (n, s) in enumerate(zip(names, shapes))
                    }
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
