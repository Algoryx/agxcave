# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

import argparse
import logging
import gymnasium as gym

from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import agxcave.agxtasks  # registers tasks


logging.basicConfig(level=logging.DEBUG, force=True)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- main
parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True, help="AGX task name")
parser.add_argument("--episodes", type=int, default=5)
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
print(args.agx_args)

# Parse config and create environment
cfg = parse_env_cfg(args.task, device="cpu", headless=False, render_mode="human")
env = gym.make(args.task, cfg=cfg, agx_args=args.agx_args)

# Main training loop
for ep in range(args.episodes):
    logger.info(f"Starting episode {ep + 1}/{args.episodes}")
    obs, info = env.reset()

    done = False
    while not done:
        # Pass None to use keyboard control
        obs, rew, term, trunc, info = env.step(None)
        done = term or trunc

        # Print keyboard control info if available
        if info.get("keyboard_override", 0):
            logger.info(f"Keyboard action: {info.get('keyboard_action')}")

env.close()
