# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utility functions for SB3 training."""

import os
import re
from datetime import datetime

_CHECKPOINT_MODEL_PATTERN = re.compile(r"^model_checkpoint_(?P<steps>\d+)_steps\.zip$")


def setup_logging_directory(experiment_name: str) -> str:
    """Setup logging directory with timestamp.

    Args:
        experiment_name: Name of the experiment

    Returns:
        Path to the created logging directory
    """
    log_root = os.path.join("logs", "sb3", experiment_name)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(log_root, timestamp)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def expected_vec_normalize_path(model_path: str) -> str:
    """Return the VecNormalize stats path expected for an SB3 model path."""
    model_dir = os.path.dirname(model_path)
    model_name = os.path.basename(model_path)

    checkpoint_match = _CHECKPOINT_MODEL_PATTERN.match(model_name)
    if checkpoint_match:
        steps = checkpoint_match.group("steps")
        return os.path.join(model_dir, f"vec_normalize_{steps}_steps.pkl")

    return os.path.join(model_dir, "vec_normalize.pkl")


def normalize_obs_enabled(agent_cfg: dict) -> bool:
    """Return whether VecNormalize should be used from the SB3 agent config.

    ``normalize_obs`` is optional for compatibility with existing agent
    configurations. When it is omitted, observation normalization is disabled.
    """
    return bool(agent_cfg and agent_cfg.get("normalize_obs", False))
