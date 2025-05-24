import torch
import numpy as np
import gymnasium as gym
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any,  Dict, Sequence as Seq, Tuple

from agxcave.agxenvs.managers.manager_base import ManagerBase
from agxcave.agxenvs.managers.manager_term_cfg import ObservationTermCfg, ObservationGroupCfg

@dataclass
class ObservationManager(ManagerBase):
    """
    Simplified single‐env ObservationManager for AGX.
    Organizes terms into groups and returns either concatenated vectors or dicts.
    """
    cfg: Any
    env: Any

    def __post_init__(self):
        # Base class parses and instantiates term_cfgs
        super().__init__(self.cfg, self.env)
        # Extract grouping
        self._group_term_names: Dict[str, list[str]] = {}
        self._group_term_cfgs:  Dict[str, list[ObservationTermCfg]] = {}
        self._group_dims:      Dict[str, list[int]] = {}
        # buffer for latest obs
        self._obs_buffer: Dict[str, torch.Tensor | Dict[str, torch.Tensor]] = {}
        # Prepare terms
        self._prepare_terms()

    @property
    def active_terms(self) -> Dict[str, list[str]]:
        return self._group_term_names

    def reset(self) -> dict[str, float]:
        # reset any class‐based term
        for group, cfgs in self._group_term_cfgs.items():
            for term in cfgs:
                if hasattr(term.func, 'reset'):
                    term.func.reset()
        return {}

    def compute(self) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
        """Compute all groups and cache last values."""
        out = {}
        for group, names in self._group_term_names.items():
            cfgs = self._group_term_cfgs[group]
            vals = []
            group_dict = {}
            for name, term_cfg in zip(names, cfgs):
                # call function
                obs = term_cfg.func(self.env, **term_cfg.params).clone()
                # apply noise
                if term_cfg.noise_std is not None:
                    std = term_cfg.noise_std
                    noise = torch.randn_like(obs) * (std if isinstance(std, torch.Tensor) else torch.tensor(std))
                    obs = obs + noise
                # apply clip if provided
                if hasattr(term_cfg, 'clip') and term_cfg.clip is not None:
                    lo, hi = term_cfg.clip
                    obs = torch.clamp(obs, lo, hi)
                # apply scale if provided
                if hasattr(term_cfg, 'scale') and term_cfg.scale is not None:
                    obs = obs * term_cfg.scale
                # flatten history (history not implemented)
                if term_cfg.flatten_history_dim and term_cfg.history_length > 0:
                    obs = obs.view(-1)
                # store
                if term_cfg.history_length > 0:
                    # history not supported in simplified version
                    pass
                vals.append(obs)
                group_dict[name] = obs
            # concatenate if needed
            group_cfg = getattr(self.cfg, group)
            if getattr(group_cfg, 'concatenate_terms', False):
                out[group] = torch.cat(vals, dim=-1)
            else:
                out[group] = group_dict
            # cache dims
            self._obs_buffer[group] = out[group]
        return out

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, list[float]]]:
        terms = []
        # single-env, ignore env_idx
        if not self._obs_buffer:
            self.compute()
        for group, data in self._obs_buffer.items():
            if isinstance(data, dict):
                for name, tensor in data.items():
                    terms.append((f"{group}-{name}", tensor.cpu().tolist()))
            else:
                vals = data.cpu().tolist()
                # if vector, split according to stored dims
                dims = self._group_dims[group]
                idx = 0
                for name, dim in zip(self._group_term_names[group], dims):
                    segment = vals[idx:idx+int(np.prod(dim))]
                    terms.append((f"{group}-{name}", segment))
                    idx += int(np.prod(dim))
        return terms

    @property
    def space(self) -> gym.Space:
        """Return a Gym space matching the current config and term dims."""
        spaces = {}
        for group, dims in self._group_dims.items():
            group_cfg = getattr(self.cfg, group)
            if getattr(group_cfg, 'concatenate_terms', False):
                total = sum(int(np.prod(d)) for d in dims)
                spaces[group] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(total,))
            else:
                sub = {}
                for name, dim in zip(self._group_term_names[group], dims):
                    sub[name] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=dim)
                spaces[group] = gym.spaces.Dict(sub)
        return gym.spaces.Dict(spaces)

    def _prepare_terms(self):
        """Parse cfg into internal lists and term dimensions."""
        for group_name, group_cfg in (self.cfg.__dict__.items() if hasattr(self.cfg, '__dict__') else self.cfg.items()):
            if group_cfg is None or not isinstance(group_cfg, ObservationGroupCfg):
                continue
            names, cfgs, dims = [], [], []
            for term_name, term_cfg in group_cfg.__dict__.items():
                if not isinstance(term_cfg, ObservationTermCfg):
                    continue
                # resolve via ManagerBase
                self._resolve_common_term_cfg(f"{group_name}/{term_name}", term_cfg, min_argc=1)
                # call once to get dim
                sample = term_cfg.func(self.env, **term_cfg.params)
                dim = tuple(sample.shape)
                # drop batch dim
                if len(dim) > 1:
                    term_dim = dim[1:]
                else:
                    term_dim = (dim[0],)
                names.append(term_name)
                cfgs.append(term_cfg)
                dims.append(term_dim)
            self._group_term_names[group_name] = names
            self._group_term_cfgs[group_name] = cfgs
            self._group_dims[group_name] = dims
