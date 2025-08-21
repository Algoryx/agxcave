# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import importlib, inspect, os, yaml
import gymnasium as gym
from typing import Any
import gymnasium as gym
import importlib
import inspect
import os
import yaml
import collections
from agxcave.agxenvs import ManagerBasedEnv


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _resolve_entry_point(entry: str) -> Any:
    """Return a Python object given <module.path:AttrName> or path/to/file.yaml."""
    if entry.endswith(".yaml"):
        # YAML file on disk or inside a module
        if os.path.isabs(entry) and os.path.exists(entry):
            with open(entry, "r", encoding="utf-8") as f:
                return yaml.full_load(f)
        # split module:path.yaml
        mod_name, file_name = entry.split(":")
        mod_path = os.path.dirname(importlib.import_module(mod_name).__file__)
        cfg_file = os.path.join(mod_path, file_name)
        with open(cfg_file, "r", encoding="utf-8") as f:
            return yaml.full_load(f)

    # Python object
    if ":" in entry:
        mod_name, attr_name = entry.split(":")
        mod  = importlib.import_module(mod_name)
        attr = getattr(mod, attr_name)
    else:
        # entry is already a callable / class
        attr = entry

    return attr() if callable(attr) else attr


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def parse_env_cfg(
    task_name: str,
    device: str | None = None,
    headless: bool | None = None,
    render_mode: str | None = None,
) -> ManagerBasedEnv:
    """
    Load the default cfg from `gym.registry` and override a few common flags.

    The env *must* be registered like:

    ```python
    gym.register(
        id="My-Task-v0",
        entry_point="agxcave.agxenvs:ManagerBasedEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "pkg.to.my_cfg:MyEnvCfg",   # or .yaml
        },
    )
    ```
    """
    # ------------------------------------------------------------------ #
    # 1) find the cfg entry-point string in the registry
    # ------------------------------------------------------------------ #
    spec = gym.spec(task_name)
    cfg_entry = spec.kwargs.get("env_cfg_entry_point")
    if cfg_entry is None:
        raise ValueError(
            f"Gym spec '{task_name}' does not define 'env_cfg_entry_point' in kwargs."
        )

    # ------------------------------------------------------------------ #
    # 2) load & instantiate
    # ------------------------------------------------------------------ #
    cfg = _resolve_entry_point(cfg_entry)

    # ------------------------------------------------------------------ #
    # 3) sanity: we expect a dataclass / class instance, not raw dict
    # ------------------------------------------------------------------ #
    if isinstance(cfg, dict):
        raise RuntimeError(
            "Loaded cfg is a dict, but ManagerBasedEnv expects a class or dataclass "
            "so that attribute access works. Wrap your YAML in a dataclass or "
            "switch to a Python cfg class."
        )

    # ------------------------------------------------------------------ #
    # 4) overrides
    # ------------------------------------------------------------------ #
    if device is not None and hasattr(cfg.sim, "device"):
        cfg.sim.device = device
    if headless is not None and hasattr(cfg.sim, "headless"):
        cfg.sim.headless = headless
    if render_mode is not None and hasattr(cfg.sim, "render_mode"):
        cfg.sim.render_mode = render_mode

    return cfg


def load_cfg_from_registry(task_name: str, entry_point_key: str):
    """Load configuration from registry.
    
    Args:
        task_name: The name of the environment.
        entry_point_key: The key of the entry point.
    
    Returns:
        The configuration from the registry.
    """
    # Get the environment spec and extract kwargs
    env_spec = gym.spec(task_name.split(":")[-1])
    cfg_entry_point = env_spec.kwargs.get(entry_point_key)
    
    # Check if entry point exists
    if cfg_entry_point is None:
        # Get existing agents and algorithms
        agents = collections.defaultdict(list)
        for k in env_spec.kwargs:
            if k.endswith("_cfg_entry_point") and k != "env_cfg_entry_point":
                spec = (
                    k.replace("_cfg_entry_point", "")
                    .replace("rl_games", "rl-games")
                    .replace("rsl_rl", "rsl-rl")
                    .split("_")
                )
                agent = spec[0].replace("-", "_")
                algorithms = [item.upper() for item in (spec[1:] if len(spec) > 1 else ["PPO"])]
                agents[agent].extend(algorithms)
        msg = "\nExisting RL library (and algorithms) config entry points: "
        for agent, algorithms in agents.items():
            msg += f"\n  |-- {agent}: {', '.join(algorithms)}"
        # Raise error
        raise ValueError(
            f"Could not find configuration for the environment: '{task_name}'."
            f"\nPlease check that the gym registry has the entry point: '{entry_point_key}'."
            f"{msg if agents else ''}"
        )
    
    # Parse the config based on type
    if isinstance(cfg_entry_point, str) and cfg_entry_point.endswith(".yaml"):
        if os.path.exists(cfg_entry_point):
            config_file = cfg_entry_point
        else:
            # Resolve path to the module location
            mod_name, file_name = cfg_entry_point.split(":")
            mod_path = os.path.dirname(importlib.import_module(mod_name).__file__)
            config_file = os.path.join(mod_path, file_name)
        
        print(f"[INFO]: Parsing configuration from: {config_file}")
        with open(config_file, encoding="utf-8") as f:
            cfg = yaml.full_load(f)
    else:
        if callable(cfg_entry_point):
            mod_path = inspect.getfile(cfg_entry_point)
            cfg_cls = cfg_entry_point()
        elif isinstance(cfg_entry_point, str):
            mod_name, attr_name = cfg_entry_point.split(":")
            mod = importlib.import_module(mod_name)
            cfg_cls = getattr(mod, attr_name)
        else:
            cfg_cls = cfg_entry_point
        
        print(f"[INFO]: Parsing configuration from: {cfg_entry_point}")
        if callable(cfg_cls):
            cfg = cfg_cls()
        else:
            cfg = cfg_cls
    
    return cfg
