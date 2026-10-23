"""Register LeRobot playback arguments without importing its runtime dependencies."""

import argparse
from pathlib import Path

from agxcave.cli.argparse_helper import add_rcs_arg

from .play_common_cli import add_common_options


def configure_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the LeRobot source parser."""
    parser = subparsers.add_parser("lerobot", help="Play a LeRobot policy.")
    parser.set_defaults(func=run)

    add_play_options(parser)
    return parser


def run(args: argparse.Namespace) -> None:
    """Load and run playback only after the LeRobot command is selected."""
    from .play_lerobot_impl import run_play

    run_play(args)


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
