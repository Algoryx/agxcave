"""Shared CLI options for the simple agents."""

import argparse

from .argparse_helper import add_rcs_arg, add_realtime_arg


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of episodes")
    add_realtime_arg(parser)
    add_rcs_arg(parser)
    parser.add_argument(
        "--render-interval",
        type=int,
        default=1,
        help="How many simulation steps to do between renderings, 1 = every timestep, 0 = never",
    )
    return parser
