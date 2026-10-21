"""CLI argument parsing utilities for LeRobot scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agxcave.cli.argparse_helper import add_rcs_arg
from agxcave.cli.play.play_common_cli import add_common_options


def parse_lerobot_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse LeRobot arguments and leave only Hydra arguments in ``sys.argv``."""
    original_argv = sys.argv.copy()
    args, hydra_args = parser.parse_known_args(original_argv[1:])
    sys.argv = [original_argv[0], *hydra_args]
    return args


def add_play_options(parser: argparse.ArgumentParser) -> None:
    """Add checkpoint playback options shared by synchronous and async clients."""
    add_common_options(parser)
    parser.set_defaults(device=None)
    parser.add_argument(
        "path",
        metavar="path",
        type=Path,
        help="Path to a LeRobot pretrained_model directory.",
    )
    parser.add_argument("--task-prompt", default="", help="Language instruction for language-conditioned policies.")
    parser.add_argument("--seed", type=int, default=0, help="Initial episode seed.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum steps per episode. Defaults to the task configuration.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Actions to execute before querying the policy for its next action chunk.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Log verbosity.",
    )
    add_rcs_arg(parser)
