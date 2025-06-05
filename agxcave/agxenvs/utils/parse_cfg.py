# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import importlib, inspect, os, yaml
import gymnasium as gym
from typing import Any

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
