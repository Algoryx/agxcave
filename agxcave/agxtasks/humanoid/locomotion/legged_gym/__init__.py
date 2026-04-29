import gymnasium as gym

from .config import *

BASE = "agxcave.agxtasks.humanoid.locomotion.legged_gym"
CONFIG = f"{BASE}.config"

gym.register(
    id="AgxCave-Locomotion-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{CONFIG}.locomotion_cfg:LocomotionEnvCfg",
        "sb3_cfg_entry_point": f"{CONFIG}.agents:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id="AgxCave-Locomotion-Laptop-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{CONFIG}.locomotion_cfg:LocomotionEnvCfg",
        "sb3_cfg_entry_point": f"{CONFIG}.agents:sb3_ppo_cfg_laptop.yaml",
    },
)
