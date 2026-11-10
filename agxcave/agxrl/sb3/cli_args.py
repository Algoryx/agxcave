# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CLI argument parsing utilities for SB3 training."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def add_sb3_args(parser: argparse.ArgumentParser):
    """Add SB3-specific arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
    parser.add_argument("--video-length", type=int, default=200, help="Length of the recorded video (in steps).")
    parser.add_argument(
        "--video-interval", type=int, default=2000, help="Interval between video recordings (in steps)."
    )
    parser.add_argument("--num-envs", type=int, default=None, help="Number of environments to simulate.")
    parser.add_argument("--task", type=str, required=True, help="Name of the task.")
    parser.add_argument(
        "--agent", type=str, default="sb3_ppo_cfg_entry_point", help="Name of the RL agent configuration entry point."
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
    parser.add_argument("--log-interval", type=int, default=100_000, help="Log data every n timesteps.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Continue the training from checkpoint.")
    parser.add_argument("--max-iterations", type=int, default=None, help="RL Policy training iterations.")
    parser.add_argument("--export-io-descriptors", action="store_true", default=False, help="Export IO descriptors.")
    parser.add_argument(
        "--keep-all-info",
        action="store_true",
        default=False,
        help="Use a slower SB3 wrapper but keep all the extra training info.",
    )
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device for training")
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb"],
        help="Logger to use for training metrics",
    )
    parser.add_argument("--save-freq", type=int, default=None, help="Save model checkpoint every N × num_envs steps")
    parser.add_argument(
        "--normalize", action="store_true", default=False, help="Use VecNormalize wrapper for observations"
    )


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
            "--export-io-descriptors",
            "--keep-all-info",
            "--normalize",
            "--deterministic",
            "--render",
            "--rcs",
        ]:
            # These are flags, just skip them
            i += 1
        elif arg in [
            "--num-envs",
            "--seed",
            "--log-interval",
            "--checkpoint",
            "--max-iterations",
            "--device",
            "--agent",
            "--video-length",
            "--video-interval",
            "--logger",
            "--save-freq",
            "--num-episodes",
            "--vec-normalize-path",
            "--total-timesteps",
            "--load-run",
            "--video-freq",
            "--video-episodes",
            "--realtime",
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


def parse_sb3_cfg(task_name: str, args_cli: argparse.Namespace):
    """Parse configuration for SB3 agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for SB3 agent based on inputs.
    """
    from agxcave.agxenvs.utils.parse_cfg import load_cfg_from_registry

    # Load the default configuration
    try:
        agent_cfg = load_cfg_from_registry(task_name, args_cli.agent)
    except ValueError as e:
        raise ValueError(f"Could not load agent config: {e}")

    return agent_cfg
