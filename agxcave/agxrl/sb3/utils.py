# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utility functions for SB3 training."""

import os
from datetime import datetime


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