import argparse
import multiprocessing as mp
import os
import random
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize


from agxcave.agxrl.sb3 import (
    create_sb3_env,
    get_wandb_callback,
    setup_logging_directory,
    setup_wandb_logging,
    Sb3VecEnvWrapper,
)

import agxcave.agxtasks  # noqa: F401 - task registration
import gymnasium as gym

from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import RockCapturingEnvCfg

env = gym.make("AgxCave-Rock-Capturing-v0", cfg=RockCapturingEnvCfg())
env.reset()

for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

env.close()
