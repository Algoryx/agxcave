"""Training CLI registration without simulation runtime imports."""

import argparse
import sys

from .argparse_helper import split_passthrough_args
from .hydra_cli_utils import add_hydra_args
from .optional_dependencies import require_extra


def configure_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(description="Train an SB3 agent on an AGX Cave task.")

    parser.add_argument("task", type=str, help="Name of the task to train.")
    parser.add_argument(
        "--algorithm",
        type=str,
        default="PPO",
        choices=["PPO", "SAC"],
        help="RL algorithm to use for training (default: PPO).",
    )
    parser.add_argument("--num-envs", type=int, default=None, help="Number of parallel environments.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device to run training on (defaults to the task configuration).",
    )
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode.")
    parser.add_argument(
        "--render-interval",
        type=int,
        default=1,
        help="How many simulation steps to do between renderings, 1 = every timestep, 0 = never",
    )
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb"],
        help="Logger to use for monitoring.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Restore weights from a checkpoint.")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Total number of timesteps to train.")
    parser.add_argument("--save-freq", type=int, default=None, help="Save checkpoints every N steps.")
    parser.add_argument("--video-freq", type=int, default=None, help="Record evaluation videos every N steps.")
    parser.add_argument("--video-episodes", type=int, default=1, help="Number of episodes per video evaluation batch.")
    parser.add_argument("--profile-envs", action="store_true", help="cProfile to profile all the environment processes")
    add_hydra_args(parser)
    parser.add_argument(
        "--wandb-project-name",
        default="AGX Cave",
        help="The project name used with W&B logging. Defaults to AGX Cave",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    # SB3's progress bar needs tqdm and rich; the logger backend is chosen on the command line.
    require_extra("sb3", "Training", "tqdm", "rich", args.logger)
    from .train_impl import main

    main(args)


if __name__ == "__main__":
    parser = configure_parser()
    cli_argv, agx_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_args
    run(args)
