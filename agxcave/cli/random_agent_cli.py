"""Random agent CLI registration without simulation runtime imports."""

import argparse
import sys

from .argparse_helper import add_rcs_arg, add_realtime_arg, split_passthrough_args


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


def run(args: argparse.Namespace) -> None:
    from .random_agent_impl import main

    main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = configure_parser(parser)
    cli_argv, agx_extra_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_extra_args
    run(args)
