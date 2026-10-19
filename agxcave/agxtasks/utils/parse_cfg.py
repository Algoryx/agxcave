import gymnasium as gym
import importlib
import inspect
import os
import yaml
import collections
from typing import cast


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
            mod_path = os.path.dirname(cast(str, importlib.import_module(mod_name).__file__))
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
