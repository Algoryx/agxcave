import argparse
import gymnasium as gym
gym_envs = set(gym.registry.keys())

import agxcave.agxtasks
all_envs = set(gym.registry.keys())

from . import train_cli
from . import random_agent_cli

def list_tasks():
    print("\nRegistered AGXCave tasks:\n")
    for key in sorted(all_envs - gym_envs):
        print(f"  - {key}")

def main():
    parser = argparse.ArgumentParser(prog="agxcave")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list-tasks
    list_parser = subparsers.add_parser("list-tasks", help="Lists all the registrated tasks")
    list_parser.set_defaults(func=lambda args: list_tasks())

    # train
    train_parser = subparsers.add_parser("train", help="Run training")
    train_parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    train_parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
    train_parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device for training")
    train_parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    train_parser.add_argument("--logger", type=str, default="tensorboard", choices=["tensorboard", "wandb"], help="Logger to use")
    train_parser.add_argument("--normalize", action="store_true", default=False, help="Use VecNormalize wrapper")
    train_parser.add_argument("--checkpoint", type=str, default=None, help="Continue training from checkpoint.")
    train_parser.add_argument("--total_timesteps", type=int, default=None, help="Total timesteps to train")
    train_parser.add_argument("--save_freq", type=int, default=None, help="Save checkpoint every N steps")
    train_parser.add_argument("--video_freq", type=int, default=None, help="Record evaluation video every N steps")
    train_parser.add_argument("--video_episodes", type=int, default=1, help="Number of episodes per video evaluation")
    train_parser.set_defaults(func=lambda args: train_cli.main(**vars(args)))

    # random agent
    random_agent_parser = subparsers.add_parser("random-agent", help="Run training")
    random_agent_parser.add_argument("task", type=str, default=None, help="Name of the task.")
    random_agent_parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    random_agent_parser.add_argument("--num_episodes", type=int, default=10, help="Run simulation in headless mode")
    random_agent_parser.set_defaults(func=lambda args: random_agent_cli.main(**vars(args)))


    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
