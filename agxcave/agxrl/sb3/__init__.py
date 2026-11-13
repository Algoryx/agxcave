# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stable Baselines3 (SB3) integration for AGX Cave environments."""

from agxcave.agxenvs.realtime_wrapper import RealtimeWrapper, optional_realtime_wrapper

from .callbacks import VecNormalizeCheckpointCallback
from .cli_args import add_sb3_args, get_task_and_clean_args, parse_sb3_cfg
from .envs import create_sb3_env
from .utils import expected_vec_normalize_path, normalize_obs_enabled, setup_training_directory, training_hydra_output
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
