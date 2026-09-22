import argparse

from .play_common_cli import add_common_options


def configure_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the LeRobot source parser."""
    parser = subparsers.add_parser("lerobot", help="Play a LeRobot policy.")
    parser.set_defaults(func=run)

    add_common_options(parser)

    return parser


def run(args: argparse.Namespace) -> None:
    raise NotImplementedError("LeRobot playback through 'agxcave play' is not implemented yet.")
