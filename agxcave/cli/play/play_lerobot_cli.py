"""Register LeRobot playback arguments without importing its runtime dependencies."""

import argparse
from pathlib import Path

from ..argparse_helper import add_rcs_arg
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
