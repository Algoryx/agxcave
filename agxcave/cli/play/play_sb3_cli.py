"""SB3 playback CLI registration without simulation runtime imports."""

import argparse

from ..argparse_helper import add_rcs_arg, add_realtime_arg
from ..hydra_cli_utils import add_hydra_args
from .play_common_cli import add_common_options


def configure_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the SB3 source parser."""
    parser = subparsers.add_parser("sb3", help="Play a Stable-Baselines3 policy.")
    parser.set_defaults(func=run)

    add_common_options(parser)
    parser.add_argument(
        "--algorithm",
        type=str,
        default="PPO",
        choices=["PPO", "SAC"],
        help="RL algorithm used for the saved model (default: PPO).",
    )
    parser.add_argument(
        "model_path",
        metavar="model-path",
        type=str,
        nargs="?",
        default=None,
        help="Path to a trained SB3 model .zip file.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic policy. Disable with --no-deterministic.",
    )
    parser.add_argument(
        "--command-device",
        choices=["keyboard", "joystick"],
        default=None,
        help="Interactively control the task command with this device.",
    )
    add_realtime_arg(parser)
    add_rcs_arg(parser)
    add_hydra_args(parser, include_multirun=False)

    return parser


def run(args: argparse.Namespace) -> None:
    from .play_sb3_impl import run

    run(args)
