import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from .config import *

BASE = "agxcave.agxtasks.locomotion"
UNITREE_H1_CONFIG = f"{BASE}.config.unitree_h1"
COMMAND_PLAY_CFG = f"{UNITREE_H1_CONFIG}.command_play_cfg:CommandPlayCfg"
ENV_CFG = f"{UNITREE_H1_CONFIG}.locomotion_cfg:LocomotionEnvCfg"


def _register_locomotion_task(task_id: str, agent_cfg: str) -> None:
    gym.register(
        id=task_id,
        entry_point="agxcave.agxenvs:ManagerBasedEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": ENV_CFG,
            "sb3_cfg_entry_point": f"{UNITREE_H1_CONFIG}.agents:{agent_cfg}",
            "command_play_cfg_entry_point": COMMAND_PLAY_CFG,
        },
    )


for num_envs in (16, 96, 192):
    _register_locomotion_task(
        task_id=agxcave_task_id(f"UnitreeH1-Locomotion-{num_envs}", version=0),
        agent_cfg=f"sb3_ppo_h1_{num_envs}.yaml",
    )
