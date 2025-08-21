# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted for AGXCave by Karam Daaboul | daaboul@fzi.de

"""Sub-module with utilities for the hydra configuration system."""

import functools
from collections.abc import Callable

try:
    import hydra
    from hydra.core.config_store import ConfigStore
    from omegaconf import DictConfig, OmegaConf
except ImportError:
    raise ImportError("Hydra is not installed. Please install it by running 'pip install hydra-core'.")

import numpy as np
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.parse_cfg import _resolve_entry_point
from agxcave.agxenvs.utils.dict import replace_slices_with_strings, replace_strings_with_slices
import gymnasium as gym


def convert_numpy_types_minimal(data):
    """Convert only problematic numpy types that cause OmegaConf to fail.
    
    This minimal approach only converts the specific numpy types that cause
    OmegaConf serialization errors, while preserving everything else.
    
    Args:
        data: Data structure that may contain numpy types
        
    Returns:
        Data structure with only problematic numpy types converted
    """
    if isinstance(data, dict):
        return {k: convert_numpy_types_minimal(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        # Only convert if all items are simple numpy types
        try:
            return type(data)(convert_numpy_types_minimal(item) for item in data)
        except:
            # If conversion fails, return original data
            return data
    elif isinstance(data, (np.floating, np.integer, np.bool_)):
        # Only convert basic numpy scalars that OmegaConf can't handle
        if isinstance(data, np.floating):
            return float(data)
        elif isinstance(data, np.integer):
            return int(data) 
        elif isinstance(data, np.bool_):
            return bool(data)
    else:
        # Leave everything else untouched
        return data


def convert_python_types_to_numpy(data, reference_data):
    """Convert Python types back to numpy types based on reference data structure.
    
    This function helps maintain the original numpy types that AGXCave expects
    by using a reference configuration to determine the expected types.
    
    Args:
        data: Data structure with Python types (from Hydra)
        reference_data: Reference data structure with original numpy types
        
    Returns:
        Data structure with Python types converted back to numpy types where appropriate
    """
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
                convert_python_types_to_numpy(item, ref_item) 
                for item, ref_item in zip(data, reference_data)
            )
        else:
            # If lengths don't match, just return the data as-is
            return data
    elif isinstance(data, float) and isinstance(reference_data, np.floating):
        return type(reference_data)(data)
    elif isinstance(data, int) and isinstance(reference_data, np.integer):
        return type(reference_data)(data)
    elif isinstance(data, bool) and isinstance(reference_data, np.bool_):
        return np.bool_(data)
    else:
        # If we can't match types or don't have a reference, return original data
        return data


def register_task_to_hydra(
    task_name: str, agent_cfg_entry_point: str
) -> tuple[ManagerBasedEnvCfg, dict]:
    """Register the task configuration to the Hydra configuration store.

    This function resolves the configuration file for the environment and agent based on the task's name.
    It then registers the configurations to the Hydra configuration store.

    Args:
        task_name: The name of the task.
        agent_cfg_entry_point: The entry point key to resolve the agent's configuration file.

    Returns:
        A tuple containing the parsed environment and agent configuration objects.
    """
    # Get task spec from gymnasium registry
    spec = gym.spec(task_name)
    env_cfg_entry = spec.kwargs.get("env_cfg_entry_point")
    if env_cfg_entry is None:
        raise ValueError(
            f"Gym spec '{task_name}' does not define 'env_cfg_entry_point' in kwargs."
        )
    
    # Load environment configuration
    env_cfg = _resolve_entry_point(env_cfg_entry)
    
    # Load agent configuration if specified
    agent_cfg = None
    if agent_cfg_entry_point:
        agent_cfg_entry = spec.kwargs.get(agent_cfg_entry_point)
        if agent_cfg_entry:
            agent_cfg = _resolve_entry_point(agent_cfg_entry)
    
    # Convert the configs to dictionary
    env_cfg_dict = env_cfg.to_dict()
    if isinstance(agent_cfg, dict) or agent_cfg is None:
        agent_cfg_dict = agent_cfg
    else:
        agent_cfg_dict = agent_cfg.to_dict()
    
    cfg_dict = {"env": env_cfg_dict, "agent": agent_cfg_dict}
    
    # Replace slices with strings because OmegaConf does not support slices
    cfg_dict = replace_slices_with_strings(cfg_dict)
    
    # Convert only problematic numpy types for OmegaConf compatibility
    cfg_dict = convert_numpy_types_minimal(cfg_dict)
    
    # Store the configuration to Hydra
    ConfigStore.instance().store(name=task_name, node=cfg_dict)
    return env_cfg, agent_cfg


def hydra_task_config(task_name: str, agent_cfg_entry_point: str):
    """Decorator to handle the Hydra configuration for a task."""
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Register the task to Hydra
            env_cfg, agent_cfg = register_task_to_hydra(task_name.split(":")[-1], agent_cfg_entry_point)

            # Define the new Hydra main function
            @hydra.main(config_path=None, config_name=task_name.split(":")[-1], version_base="1.3")
            def hydra_main(hydra_env_cfg: DictConfig, env_cfg=env_cfg, agent_cfg=agent_cfg):
                # Convert to a native dictionary
                hydra_env_cfg = OmegaConf.to_container(hydra_env_cfg, resolve=True)
                
                # Replace strings with slices
                hydra_env_cfg = replace_strings_with_slices(hydra_env_cfg)
                
                # Fix friction coefficients
                def fix_friction_coefficients(data):
                    if isinstance(data, dict):
                        result = {}
                        for key, value in data.items():
                            if key == 'friction_coefficient':
                                if isinstance(value, tuple) and len(value) == 2:
                                    coeff_value, direction_data = value
                                    if isinstance(direction_data, dict) and '_value_' in direction_data:
                                        if direction_data['_value_'] == 2:
                                            result[key] = coeff_value
                                        else:
                                            result[key] = (coeff_value, direction_data['_value_'])
                                    else:
                                        result[key] = value
                                else:
                                    result[key] = value
                            elif isinstance(value, (dict, list)):
                                result[key] = fix_friction_coefficients(value)
                            else:
                                result[key] = value
                        return result
                    elif isinstance(data, list):
                        return [fix_friction_coefficients(item) for item in data]
                    else:
                        return data
                
                # Apply the fix
                hydra_env_cfg["env"] = fix_friction_coefficients(hydra_env_cfg["env"])
                
                # Update configs
                env_cfg.from_dict(hydra_env_cfg["env"])
                
                if isinstance(agent_cfg, dict) or agent_cfg is None:
                    agent_cfg = hydra_env_cfg["agent"]
                else:
                    agent_cfg.from_dict(hydra_env_cfg["agent"])
                
                # Call the original function
                func(env_cfg, agent_cfg, *args, **kwargs)

            # Call the new Hydra main function
            hydra_main()

        return wrapper
    return decorator