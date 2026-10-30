import logging
import gymnasium as gym
import argparse
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper, KeyBoardListenerWrapper
import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from .argparse_helper import build_agx_args, realtime_from_args

logging.basicConfig(level=logging.INFO, force=True)

logger = logging.getLogger(__name__)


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
    real_time = realtime_from_args(args_namespace)
    env = optional_realtime_wrapper(env, real_time=bool(real_time), real_time_factor=real_time or 1.0)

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
            total_reward += float(reward)
            if "cost" in info:
                total_cost += info["cost"]
            done = terminated or truncated

        logger.info(f"Episode {ep + 1} finished. Total reward: {total_reward}")
        if "cost" in info:
            logger.info(f"Total cost: {total_cost}")
