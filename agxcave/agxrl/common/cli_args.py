# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CLI argument parsing utilities."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def get_task_and_clean_args():
    """Parse CLI args and remove custom args before Hydra processes them.

    Returns:
        tuple: (task_name, original_argv) where task_name is extracted from CLI
               and original_argv contains the original arguments for parsing.
    """
    task_name = None

    # Parse our custom arguments and remove them from sys.argv
    original_argv = sys.argv.copy()
    cleaned_argv = [sys.argv[0]]  # Keep script name

    i = 1
    while i < len(original_argv):
        arg = original_argv[i]
        if arg == "--task" and i + 1 < len(original_argv):
            task_name = original_argv[i + 1]
            i += 2  # Skip both --task and its value
        elif arg in [
            "--headless",
            "--video",
            "--export_io_descriptors",
            "--keep_all_info",
            "--normalize",
            "--deterministic",
            "--render",
            "--rcs",
            "--debug_visualize_queue_size",
        ]:
            # These are flags, just skip them
            i += 1
        elif arg in [
            "--num_envs",
            "--seed",
            "--log_interval",
            "--checkpoint",
            "--model_path",
            "--run_dir",
            "--max_iterations",
            "--device",
            "--agent",
            "--video_length",
            "--video_interval",
            "--logger",
            "--save_freq",
            "--num_episodes",
            "--vec_normalize_path",
            "--total_timesteps",
            "--load_run",
            "--video_freq",
            "--video_episodes",
            "--realtime",
            "--task_prompt",
            "--log_level",
            "--ckpt_dir",
            "--server_address",
            "--policy_device",
            "--client_device",
            "--fps",
            "--actions_per_chunk",
            "--chunk_size_threshold",
            "--aggregate_fn_name",
            "--max_steps",
            "--n_action_steps",
            "--server_adress",
            "--aggregate_fn_name",
        ]:
            # These have values, skip both arg and value
            if i + 1 < len(original_argv):
                i += 2
            else:
                i += 1
        else:
            # Keep this argument for Hydra
            cleaned_argv.append(arg)
            i += 1

    # Update sys.argv for Hydra
    sys.argv = cleaned_argv

    return task_name, original_argv
