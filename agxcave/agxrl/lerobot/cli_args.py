"""CLI argument parsing utilities for LeRobot scripts."""

from __future__ import annotations

import argparse
import sys

from agxcave.cli.play.play_lerobot_cli import add_play_options as add_play_options


def parse_lerobot_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse LeRobot arguments and leave only Hydra arguments in ``sys.argv``."""
    original_argv = sys.argv.copy()
    args, hydra_args = parser.parse_known_args(original_argv[1:])
    sys.argv = [original_argv[0], *hydra_args]
    return args
