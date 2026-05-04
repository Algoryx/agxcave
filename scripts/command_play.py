import argparse

from agxcave.cli import command_play_cli


if __name__ == "__main__":
    parser = command_play_cli.configure_parser(argparse.ArgumentParser())
    args = parser.parse_args()
    command_play_cli.main(args_namespace=args)
