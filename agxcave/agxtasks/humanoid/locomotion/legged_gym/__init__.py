import gymnasium as gym
from .locomotion import *

BASE = "agxcave.agxtasks.humanoid"
LOCOMOTION_CONFIG = f"{BASE}.locomotion.config"

# ---------------------------------------------------------
# 1. THE THREADRIPPER ENVIRONMENT (192 Envs)
# ---------------------------------------------------------
gym.register(
    id="AgxCave-Locomotion-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LOCOMOTION_CONFIG}.locomotion_cfg:LocomotionEnvCfg",
        "sb3_cfg_entry_point": f"{LOCOMOTION_CONFIG}.agents:sb3_ppo_cfg.yaml", 
    },
)

# ---------------------------------------------------------
# 2. THE LAPTOP TESTING ENVIRONMENT (16 Envs)
# ---------------------------------------------------------
gym.register(
    id="AgxCave-Locomotion-Laptop-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LOCOMOTION_CONFIG}.locomotion_cfg:LocomotionEnvCfg",
        "sb3_cfg_entry_point": f"{LOCOMOTION_CONFIG}.agents:sb3_ppo_cfg_laptop.yaml", 
    },
)