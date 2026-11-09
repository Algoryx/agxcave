import logging
import gymnasium as gym
import argparse
import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.cli.argparse_helper import add_rcs_arg, add_realtime_arg, build_agx_args, realtime_from_args
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.agxrl.sb3.wrappers import KeyBoardListenerWrapper

logging.basicConfig(level=logging.INFO, force=True)

logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True, help="Name of the task (e.g., agxcave/Rock-Capturing-v0)")
parser.add_argument("--num-episodes", type=int, default=5, help="Number of episodes to run")
parser.add_argument("--headless", action="store_true", default=False, help="Run in headless mode")
add_realtime_arg(parser)
add_rcs_arg(parser)
parser.add_argument(
    "--render-interval",
    type=int,
    default=1,
    help="How many simulation steps to do between renderings, 1 = every timestep, 0 = never",
)
parser.add_argument(
    "agx_args",
    nargs=argparse.REMAINDER,
    help=(
        "All remaining flags after '--' go to AGX. \n"
        "For example: -- --useShadows --captureVideo 1. \n"
        "See agxViewer --help for available agx args."
    ),
)

args = parser.parse_args()
cfg = parse_env_cfg(args.task, device="cpu", headless=args.headless, render_interval=args.render_interval)
agx_args = build_agx_args(args.agx_args, rcs=args.rcs)
env = gym.make(args.task, cfg=cfg, agx_args=agx_args)
headless = getattr(args, "headless", False)
if not headless:
    env = KeyBoardListenerWrapper(env)
real_time = realtime_from_args(args)
env = optional_realtime_wrapper(env, real_time=bool(real_time), real_time_factor=real_time or 1.0)

for ep in range(args.num_episodes):
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    total_cost = 0.0
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if "cost" in info:
            total_cost += info["cost"]
        done = terminated or truncated

    logger.info(f"Episode {ep + 1} finished. Total reward: {total_reward}")
    if "cost" in info:
        logger.info(f"Total cost: {total_cost}")

env.close()
