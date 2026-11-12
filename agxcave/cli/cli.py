import argparse
import sys

from . import random_agent_cli, train_cli, zero_agent_cli
from .argparse_helper import split_passthrough_args
from .play import play_cli
from .play_async import play_async_cli


def list_tasks(_):
    from agxcave.agxtasks import get_registered_task_ids

    print("\nRegistered AGXCave tasks:\n")
    for key in sorted(get_registered_task_ids()):
        print(f"  - {key}")


def main():
    parser = argparse.ArgumentParser(prog="agxcave")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list-tasks
    list_parser = subparsers.add_parser("list-tasks", help="Lists all the registered tasks")
    list_parser.set_defaults(func=list_tasks)

    # train
    train_parser = subparsers.add_parser("train", help="Run training")
    train_parser = train_cli.configure_parser(train_parser)
    train_parser.set_defaults(func=train_cli.run)

    # random agent
    random_agent_parser = subparsers.add_parser("random-agent", help="Run an agent that sends random actions")
    random_agent_parser = random_agent_cli.configure_parser(random_agent_parser)
    random_agent_parser.set_defaults(func=random_agent_cli.run)

    # zero agent
    zero_agent_parser = subparsers.add_parser("zero-agent", help="Run an agent that sends zero actions")
    zero_agent_parser = zero_agent_cli.configure_parser(zero_agent_parser)
    zero_agent_parser.set_defaults(func=zero_agent_cli.run)

    play_parser = subparsers.add_parser("play", help="Play back a trained policy")
    play_parser = play_cli.configure_parser(play_parser)

    play_async_parser = subparsers.add_parser("play-async", help="Play back a trained policy with async inference")
    play_async_cli.configure_parser(play_async_parser)

    cli_argv, agx_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_args
    args.func(args)


if __name__ == "__main__":
    main()
