# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted for AGXCave by Karam Daaboul | daaboul@fzi.de

"""Sub-module with utilities for the hydra configuration system."""

import functools
from collections.abc import Callable
from enum import Enum
from typing import Any, Concatenate, cast, overload

try:
    import hydra
    from hydra.core.config_store import ConfigStore
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from omegaconf import DictConfig, OmegaConf
except ImportError:
    raise ImportError("Hydra is not installed. Please install it by running 'pip install hydra-core'.")

import numpy as np
import gymnasium as gym

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.configclass import ConfigBase
from agxcave.agxenvs.utils.dict import replace_slices_with_strings, replace_strings_with_slices
from agxcave.agxenvs.utils.parse_cfg import _resolve_entry_point


# Your existing helper functions (convert_numpy_types_minimal, etc.) are fine and remain unchanged.
@overload
def convert_numpy_types_minimal[K](data: dict[K, Any]) -> dict[K, Any]: ...


@overload
def convert_numpy_types_minimal(data: object) -> object: ...


def convert_numpy_types_minimal(data: Any) -> Any:
    if isinstance(data, dict):
        return {k: convert_numpy_types_minimal(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        try:
            return type(data)(convert_numpy_types_minimal(item) for item in data)
        except Exception:
            return data
    elif isinstance(data, (np.floating, np.integer, np.bool_)):
        if isinstance(data, np.floating):
            return float(data)
        elif isinstance(data, np.integer):
            return int(data)
        elif isinstance(data, np.bool_):
            return bool(data)
    else:
        return data


def convert_python_types_to_numpy(data, reference_data):
    if isinstance(data, dict) and isinstance(reference_data, dict):
        result = {}
        for k, v in data.items():
            if k in reference_data:
                result[k] = convert_python_types_to_numpy(v, reference_data[k])
            else:
                result[k] = v
        return result
    elif isinstance(data, (list, tuple)) and isinstance(reference_data, (list, tuple)):
        if len(data) == len(reference_data):
            return type(data)(
                convert_python_types_to_numpy(item, ref_item) for item, ref_item in zip(data, reference_data)
            )
        else:
            return data
    elif isinstance(data, float) and isinstance(reference_data, np.floating):
        return type(reference_data)(data)
    elif isinstance(data, int) and isinstance(reference_data, np.integer):
        return type(reference_data)(data)
    elif isinstance(data, bool) and isinstance(reference_data, np.bool_):
        return np.bool_(data)
    else:
        return data


def _rehydrate_enum_values(value: Any, reference: Any) -> Any:
    """Restore serialized enum values using the registered config as a type guide."""
    if isinstance(reference, Enum):
        if isinstance(value, str) and value in type(reference).__members__:
            return type(reference)[value]
        if isinstance(value, dict) and "_value_" in value and isinstance(value.get("_name_"), str):
            return type(reference)[value["_name_"]]
    if isinstance(value, dict):
        reference_values = vars(reference) if hasattr(reference, "__dict__") else reference
        if not isinstance(reference_values, dict):
            reference_values = {}
        return {key: _rehydrate_enum_values(item, reference_values.get(key)) for key, item in value.items()}
    if isinstance(value, list):
        reference_values = reference if isinstance(reference, (list, tuple)) else ()
        return [
            _rehydrate_enum_values(item, reference_values[index] if index < len(reference_values) else None)
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        reference_values = reference if isinstance(reference, (list, tuple)) else ()
        return tuple(
            _rehydrate_enum_values(item, reference_values[index] if index < len(reference_values) else None)
            for index, item in enumerate(value)
        )
    return value


def hydra_overrides_to_config(overrides: list[str]) -> DictConfig:
    """Parse Hydra value syntax without resolving references before merging."""
    cfg = OmegaConf.create({})
    for override in OverridesParser.create().parse_overrides(overrides):
        OmegaConf.update(cfg, override.key_or_group, override.value(), merge=True)
    return cfg


def _store_task_config(task_name: str, cfg_dict: dict):
    namespace, separator, name = task_name.rpartition("/")
    if separator:
        ConfigStore.instance().store(group=namespace, name=name, node=cfg_dict, package="_global_")
    else:
        ConfigStore.instance().store(name=task_name, node=cfg_dict)


def register_task_to_hydra(
    task_name: str, agent_cfg_entry_point: str
) -> tuple[ManagerBasedEnvCfg, ConfigBase | dict[str, Any] | None]:
    spec = gym.spec(task_name)
    env_cfg_entry = spec.kwargs.get("env_cfg_entry_point")
    if env_cfg_entry is None:
        raise ValueError(f"Gym spec '{task_name}' does not define 'env_cfg_entry_point' in kwargs.")
    env_cfg = _resolve_entry_point(env_cfg_entry)
    agent_cfg: ConfigBase | dict[str, Any] | None = None
    if agent_cfg_entry_point:
        agent_cfg_entry = spec.kwargs.get(agent_cfg_entry_point)
        if agent_cfg_entry:
            agent_cfg = _resolve_entry_point(agent_cfg_entry)
    env_cfg_dict = env_cfg.to_dict()
    if isinstance(agent_cfg, dict) or agent_cfg is None:
        agent_cfg_dict = agent_cfg
    else:
        agent_cfg_dict = agent_cfg.to_dict()
    cfg_dict = {"env": env_cfg_dict, "agent": agent_cfg_dict}
    cfg_dict = replace_slices_with_strings(cfg_dict)
    cfg_dict = convert_numpy_types_minimal(cfg_dict)
    _store_task_config(task_name, cfg_dict)
    return env_cfg, agent_cfg


def hydra_task_config[**P](
    task_name: str, agent_cfg_entry_point: str
) -> Callable[[Callable[Concatenate[Any, Any, P], Any]], Callable[P, None]]:
    """Decorator to handle the Hydra configuration for a task."""

    def decorator(func: Callable[Concatenate[Any, Any, P], Any]) -> Callable[P, None]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
            env_cfg, agent_cfg = register_task_to_hydra(task_name.split(":")[-1], agent_cfg_entry_point)

            @hydra.main(config_path=None, config_name=task_name.split(":")[-1], version_base="1.3")
            def hydra_main(hydra_cfg: DictConfig, env_cfg=env_cfg, agent_cfg=agent_cfg):
                # to_container returns a dict for a DictConfig input
                hydra_cfg_dict = cast(dict, OmegaConf.to_container(hydra_cfg, resolve=True))
                hydra_cfg_dict = replace_strings_with_slices(hydra_cfg_dict)

                hydra_cfg_dict["env"] = _rehydrate_enum_values(hydra_cfg_dict["env"], env_cfg)
                hydra_cfg_dict["agent"] = _rehydrate_enum_values(hydra_cfg_dict["agent"], agent_cfg)

                env_cfg.from_dict(hydra_cfg_dict["env"])
                if isinstance(agent_cfg, dict) or agent_cfg is None:
                    agent_cfg = hydra_cfg_dict["agent"]
                else:
                    agent_cfg.from_dict(hydra_cfg_dict["agent"])

                func(env_cfg, agent_cfg, *args, **kwargs)

            hydra_main()

        return wrapper

    return decorator
