# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted for AGXCave by Karam Daaboul | daaboul@fzi.de

"""Sub-module with utilities for the hydra configuration system."""

import functools
from collections.abc import Callable
from typing import Any, Concatenate, ParamSpec, cast

try:
    import hydra
    from hydra.core.config_store import ConfigStore
    from omegaconf import DictConfig, OmegaConf
except ImportError:
    raise ImportError("Hydra is not installed. Please install it by running 'pip install hydra-core'.")

import numpy as np
import gymnasium as gym

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.parse_cfg import _resolve_entry_point
from agxcave.agxenvs.utils.dict import replace_slices_with_strings, replace_strings_with_slices

# Import the Enum class we need to reconstruct
from agxcave.agxenvs.scene.materials.contact_material_cfg import ParamDirection

_P = ParamSpec("_P")


# Your existing helper functions (convert_numpy_types_minimal, etc.) are fine and remain unchanged.
def convert_numpy_types_minimal(data):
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


def _store_task_config(task_name: str, cfg_dict: dict):
    namespace, separator, name = task_name.rpartition("/")
    if separator:
        ConfigStore.instance().store(group=namespace, name=name, node=cfg_dict, package="_global_")
    else:
        ConfigStore.instance().store(name=task_name, node=cfg_dict)


def register_task_to_hydra(task_name: str, agent_cfg_entry_point: str) -> tuple[ManagerBasedEnvCfg, dict]:
    spec = gym.spec(task_name)
    env_cfg_entry = spec.kwargs.get("env_cfg_entry_point")
    if env_cfg_entry is None:
        raise ValueError(f"Gym spec '{task_name}' does not define 'env_cfg_entry_point' in kwargs.")
    env_cfg = _resolve_entry_point(env_cfg_entry)
    agent_cfg = None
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


def hydra_task_config(
    task_name: str, agent_cfg_entry_point: str
) -> Callable[[Callable[Concatenate[Any, Any, _P], Any]], Callable[_P, None]]:
    """Decorator to handle the Hydra configuration for a task."""

    def decorator(func: Callable[Concatenate[Any, Any, _P], Any]) -> Callable[_P, None]:
        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> None:
            env_cfg, agent_cfg = register_task_to_hydra(task_name.split(":")[-1], agent_cfg_entry_point)

            @hydra.main(config_path=None, config_name=task_name.split(":")[-1], version_base="1.3")
            def hydra_main(hydra_cfg: DictConfig, env_cfg=env_cfg, agent_cfg=agent_cfg):
                # to_container returns a dict for a DictConfig input
                hydra_cfg_dict = cast(dict, OmegaConf.to_container(hydra_cfg, resolve=True))
                hydra_cfg_dict = replace_strings_with_slices(hydra_cfg_dict)

                # ... (your reconstruct_enums_in_config function stays here) ...
                def reconstruct_enums_in_config(data):
                    # ... (no changes needed inside this function) ...
                    if isinstance(data, dict):
                        return {k: reconstruct_enums_in_config(v) for k, v in data.items()}
                    elif isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (list, tuple)):
                        return type(data)(reconstruct_enums_in_config(item) for item in data)
                    elif isinstance(data, (list, tuple)) and len(data) == 2 and isinstance(data[1], dict):
                        value = data[0]
                        enum_dict = data[1]
                        if "_name_" in enum_dict:
                            enum_name = enum_dict["_name_"]
                            try:
                                reconstructed_enum = ParamDirection[enum_name]
                                # Add a print here to confirm the fix is happening
                                return (value, reconstructed_enum)
                            except KeyError:
                                print(f"Warning: Could not find Enum member '{enum_name}' in ParamDirection.")
                                return data
                        else:
                            return data
                    else:
                        return data

                hydra_cfg_dict["env"] = reconstruct_enums_in_config(hydra_cfg_dict["env"])

                env_cfg.from_dict(hydra_cfg_dict["env"])
                if isinstance(agent_cfg, dict) or agent_cfg is None:
                    agent_cfg = hydra_cfg_dict["agent"]
                else:
                    agent_cfg.from_dict(hydra_cfg_dict["agent"])

                func(env_cfg, agent_cfg, *args, **kwargs)

            hydra_main()

        return wrapper

    return decorator
