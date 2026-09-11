import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from .config import *

BASE = "agxcave.agxtasks.WARA.config"
BASE_ENV = f"{BASE}.wara_task_cfg"

gym.register(
    id=agxcave_task_id("Wara-Joint-Space", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE_ENV}:WaraJointSpaceActionEnv",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Task-Space", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE_ENV}:WaraTaskSpaceActionEnv",
        # "teleoperation_cfg_entry_point": f"{BASE}.task_space_teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Joint-Space-Policy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE_ENV}:WaraSimpleLiftPolicy",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
        "sb3_cfg_entry_point": f"{BASE}.agents:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Cube-Lift-Policy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE}.cube_lift_cfg:WaraCubeLiftSimpleEnvCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
        "sb3_cfg_entry_point": f"{BASE}.agents:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Cube-Lift-Cameras", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE}.cube_lift_cfg:WaraCubeLiftCamerasEnvCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
        "sb3_cfg_entry_point": f"{BASE}.agents:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Single-Part-Lift-Policy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE}.big_volvo_part_cfg:WaraPartLiftPolicy",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
        "sb3_cfg_entry_point": f"{BASE}.agents:sb3_ppo_cfg.yaml",
    },
)
