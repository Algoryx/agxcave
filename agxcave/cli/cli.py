import argparse
import gymnasium as gym
gym_envs = set(gym.registry.keys())

import agxcave.agxtasks
all_envs = set(gym.registry.keys())

from . import train_cli
from . import random_agent_cli
from . import play_cli
from . import command_play_cli


def list_tasks(_):
    print("\nRegistered AGXCave tasks:\n")
    for key in sorted(all_envs - gym_envs):
        print(f"  - {key}")

def main():
    parser = argparse.ArgumentParser(prog="agxcave")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list-tasks
    list_parser = subparsers.add_parser("list-tasks", help="Lists all the registrated tasks")
    list_parser.set_defaults(func=list_tasks)

    # train
    train_parser = subparsers.add_parser("train", help="Run training")
    train_parser = train_cli.configure_parser(train_parser)
    train_parser.set_defaults(func=train_cli.main)

    # random agent
    random_agent_parser = subparsers.add_parser("random-agent", help="Run training")
    random_agent_parser = random_agent_cli.configure_parser(random_agent_parser)
    random_agent_parser.set_defaults(func=random_agent_cli.main)

    play_parser = subparsers.add_parser("play", help="Play back a trained SB3 policy")
    play_parser = play_cli.configure_parser(play_parser)
    play_parser.set_defaults(func=play_cli.main)

    # command-play parser
    command_play_parser = subparsers.add_parser(
        "command-play",
         help="Play a trained policy while steering command terms interactively.",
    )
    command_play_cli.configure_parser(command_play_parser)
    command_play_parser.set_defaults(func=command_play_cli.main)


    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
