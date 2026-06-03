import argparse
import sys

from agxcave.cli import command_play_cli
from agxcave.cli.argparse_helper import split_passthrough_args


if __name__ == "__main__":
    parser = command_play_cli.configure_parser(argparse.ArgumentParser())
    cli_argv, agx_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_args
    command_play_cli.main(args_namespace=args)
