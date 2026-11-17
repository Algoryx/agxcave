# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stable Baselines3 (SB3) integration for AGX Cave environments."""

from importlib import import_module
from typing import TYPE_CHECKING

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
    """Load exports on first use, so importing the generic wrappers does not load SB3 training code."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Lazy module exports require attribute lookup; these are not instance fields.
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value
