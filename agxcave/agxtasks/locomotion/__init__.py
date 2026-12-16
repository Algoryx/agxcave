import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from .config import *

BASE = "agxcave.agxtasks.locomotion"
UNITREE_H1_CONFIG = f"{BASE}.config.unitree_h1"
COMMAND_PLAY_CFG = f"{UNITREE_H1_CONFIG}.command_play_cfg:CommandPlayCfg"
ENV_CFG = f"{UNITREE_H1_CONFIG}.locomotion_cfg:LocomotionEnvCfg"


gym.register(
    id=agxcave_task_id("UnitreeH1-Locomotion", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ENV_CFG,
        "sb3_ppo_cfg_entry_point": f"{UNITREE_H1_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "command_play_cfg_entry_point": COMMAND_PLAY_CFG,
    },
)


gym.register(
    id=agxcave_task_id("UnitreeH1-Locomotion-DeformableTerrain", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{UNITREE_H1_CONFIG}.deformable_locomotion_cfg:DeformableLocomotionEnvCfg",
        "sb3_ppo_cfg_entry_point": f"{UNITREE_H1_CONFIG}.agents:sb3_ppo_deformable_cfg.yaml",
        "command_play_cfg_entry_point": COMMAND_PLAY_CFG,
    },
)
