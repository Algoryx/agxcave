# Karam Daaboul | daaboul@fzi.de
import argparse
import numpy as np
import torch
import gymnasium as gym

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import agxcave.agxtasks                                 # registers tasks


# ---------------------------------------------------------------- main
parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True, help="AGX task name")
parser.add_argument("--episodes", type=int, default=5)
args = parser.parse_args()

# Parse config and create environment
cfg = parse_env_cfg(args.task, device="cpu", headless=False, render_mode="human")
env = gym.make(args.task, cfg=cfg)

# Main training loop
for ep in range(args.episodes):
    print(f"\n[INFO] Starting episode {ep + 1}/{args.episodes}")
    obs, info = env.reset()
    
    done = False
    while not done:
        # Pass None to use keyboard control
        obs, rew, term, trunc, info = env.step(None)
        done = term or trunc
        
        # Print keyboard control info if available
        if info.get("keyboard_override", 0):
            print(f"[INFO] Keyboard action: {info.get('keyboard_action')}")

env.close()
