# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stable Baselines3 (SB3) integration for AGX Cave environments.

The exports below are loaded lazily, on first use. Importing a submodule such as
``agxcave.agxrl.sb3.wrappers`` runs this file first; eager imports here would load
SB3 training code (callbacks, envs, vec-env wrappers) for commands that only need
the generic wrappers, such as ``agxcave zero-agent``.

To add an export, update all three places below: the ``TYPE_CHECKING`` imports,
``__all__`` and ``_EXPORT_MODULES``.
"""

from importlib import import_module
from typing import TYPE_CHECKING

# 1. Imports for static analysis only. TYPE_CHECKING is False at runtime, so these
#    lines never execute; Pyright and IDEs still read them to resolve the types and
#    go-to-definition of the lazy exports.
if TYPE_CHECKING:
    from agxcave.agxenvs.realtime_wrapper import RealtimeWrapper, optional_realtime_wrapper

    from .callbacks import VecNormalizeCheckpointCallback
    from .cli_args import add_sb3_args, get_task_and_clean_args, parse_sb3_cfg
    from .envs import create_sb3_env
    from .utils import (
        expected_vec_normalize_path,
        normalize_obs_enabled,
        setup_training_directory,
        training_hydra_output,
    )
    from .vecenv_wrapper import Sb3VecEnvWrapper
    from .wandb_utils import get_wandb_callback, setup_wandb_logging
    from .wrappers import EpisodeStatsWrapper

# 2. Public API. Defines what `from agxcave.agxrl.sb3 import *` provides and tells
#    linters and readers which names are exported, since none of them are defined
#    in this file at import time.
__all__ = [
    "add_sb3_args",
    "parse_sb3_cfg",
    "get_task_and_clean_args",
    "create_sb3_env",
    "expected_vec_normalize_path",
    "normalize_obs_enabled",
    "setup_training_directory",
    "training_hydra_output",
    "EpisodeStatsWrapper",
    "RealtimeWrapper",
    "optional_realtime_wrapper",
    "Sb3VecEnvWrapper",
    "setup_wandb_logging",
    "get_wandb_callback",
    "VecNormalizeCheckpointCallback",
]

# 3. Where each export lives: export name -> module to import it from. Relative
#    names (".utils") are resolved against this package.
_EXPORT_MODULES = {
    "add_sb3_args": ".cli_args",
    "parse_sb3_cfg": ".cli_args",
    "get_task_and_clean_args": ".cli_args",
    "create_sb3_env": ".envs",
    "expected_vec_normalize_path": ".utils",
    "normalize_obs_enabled": ".utils",
    "setup_training_directory": ".utils",
    "training_hydra_output": ".utils",
    "EpisodeStatsWrapper": ".wrappers",
    "RealtimeWrapper": "agxcave.agxenvs.realtime_wrapper",
    "optional_realtime_wrapper": "agxcave.agxenvs.realtime_wrapper",
    "Sb3VecEnvWrapper": ".vecenv_wrapper",
    "setup_wandb_logging": ".wandb_utils",
    "get_wandb_callback": ".wandb_utils",
    "VecNormalizeCheckpointCallback": ".callbacks",
}


def __getattr__(name: str):
    """Load an export the first time it is used.

    Python calls a module-level ``__getattr__`` automatically when an attribute is not
    found in the module (PEP 562), for example on ``from agxcave.agxrl.sb3 import
    create_sb3_env`` or ``agxcave.agxrl.sb3.create_sb3_env``. The loaded value is
    stored in the module globals, so later lookups find it directly and skip this
    function.
    """
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Lazy module exports require attribute lookup; these are not instance fields.
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value
