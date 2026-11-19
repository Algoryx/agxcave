"""Shared simulation loop for simple agents."""

import argparse
import logging
from collections.abc import Callable

import gymnasium as gym
from gymnasium.spaces import Space

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.sb3.wrappers import KeyBoardListenerWrapper

from .argparse_helper import build_agx_args, realtime_from_args

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

ActionProvider = Callable[[Space], object]


def run_agent(args_namespace: argparse.Namespace, action_provider: ActionProvider) -> None:
    task = args_namespace.task
    headless = args_namespace.headless
    if task is None:
        raise ValueError("You must provide a task to run an agent.")

    agx_args = build_agx_args(args_namespace.agx_args, rcs=args_namespace.rcs)
    cfg = parse_env_cfg(task, device="cpu", headless=headless, render_interval=args_namespace.render_interval)
    env = gym.make(task, cfg=cfg, agx_args=agx_args)
    if not headless:
        env = KeyBoardListenerWrapper(env)
    real_time = realtime_from_args(args_namespace)
    env = optional_realtime_wrapper(env, real_time=bool(real_time), real_time_factor=real_time or 1.0)

    exit_early = False
    for ep in range(args_namespace.num_episodes):
        if exit_early:
            break

        _, info = env.reset()
        done = False
        total_reward = 0.0
        total_cost = 0.0
        while not done:
            action = action_provider(env.action_space)
            try:
                _, reward, terminated, truncated, info = env.step(action)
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
