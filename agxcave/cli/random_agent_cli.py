import logging
import gymnasium as gym
import argparse
import sys
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper, KeyBoardListenerWrapper, optional_realtime_wrapper
import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from .argparse_helper import add_rcs_arg, add_realtime_arg, build_agx_args, resolve_realtime_arg, split_passthrough_args

logging.basicConfig(level=logging.INFO, force=True)

logger = logging.getLogger(__name__)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes")
    add_realtime_arg(parser)
    add_rcs_arg(parser)
    parser.add_argument(
        "--render-interval",
        type=int,
        default=1,
        help="How many simulation steps to do between renderings, 1 = every timestep, 0 = never",
    )
    return parser


def main(args_namespace: argparse.Namespace):
    task = args_namespace.task
    headless = args_namespace.headless
    num_episodes = args_namespace.num_episodes
    agx_args = build_agx_args(getattr(args_namespace, "agx_args", None), rcs=getattr(args_namespace, "rcs", False))
    if task is None:
        raise ValueError("You must provide task to run a random agent.")
    cfg = parse_env_cfg(task, device="cpu", headless=headless, render_interval=args_namespace.render_interval)
    base_env = gym.make(task, cfg=cfg, agx_args=agx_args)
    env = EpisodeStatsWrapper(base_env)
    if not headless:
        env = KeyBoardListenerWrapper(env)
    real_time = resolve_realtime_arg(getattr(args_namespace, "realtime", None), headless=headless)
    env = optional_realtime_wrapper(env, real_time=real_time)

    exit_early = False

    for ep in range(num_episodes):
        if exit_early:
            break

        _, info = env.reset()
        done = False
        total_reward = 0.0
        total_cost = 0.0
        while not done:
            action = env.action_space.sample()
            try:
                obs, reward, terminated, truncated, info = env.step(action)
            except ExitException as e:
                print(e)
                exit_early = True
                break
            total_reward += reward
            if "cost" in info:
                total_cost += info["cost"]
            done = terminated or truncated

        logger.info(f"Episode {ep + 1} finished. Total reward: {total_reward}")
        if "cost" in info:
            logger.info(f"Total cost: {total_cost}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = configure_parser(parser)
    cli_argv, agx_extra_args = split_passthrough_args(sys.argv[1:])
    args = parser.parse_args(cli_argv)
    args.agx_args = agx_extra_args
    main(args_namespace=args)
