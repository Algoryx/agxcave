import logging
import gymnasium as gym
import argparse
import agxcave.agxtasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

logging.basicConfig(level=logging.INFO, force=True)

logger = logging.getLogger(__name__)

def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument("--num_episodes", type=int, default=10, help="Run simulation in headless mode")
    return parser

def main(task: str, headless: bool = False, num_episodes: int = 10, **kwargs):
    print(task, headless, num_episodes, kwargs)
    if headless:
        render_mode = None
    else:
        render_mode = "human"
    render_mode = "human"
    cfg = parse_env_cfg(task, device="cpu", headless=headless, render_mode=render_mode)
    env = gym.make(task, cfg=cfg, agx_args=[])

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        total_cost = 0.0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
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
    main(**vars(parser.parse_args()))
