import argparse

from . import play_lerobot_cli, play_sb3_cli


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    subparsers = parser.add_subparsers(dest="source", required=True)
    play_sb3_cli.configure_parser(subparsers)
    play_lerobot_cli.configure_parser(subparsers)
    return parser
