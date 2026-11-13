"""Random agent CLI registration without simulation runtime imports."""

import argparse
import sys

from .agent_common_cli import configure_parser
from .argparse_helper import split_passthrough_args


def run(args: argparse.Namespace) -> None:
    from .agent_impl import run_agent

    run_agent(args, lambda action_space: action_space.sample())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = configure_parser(parser)
    cli_argv, agx_extra_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_extra_args
    run(args)
