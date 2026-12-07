import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from .config import *

BASE = "agxcave.agxtasks.WARA.config"
BASE_ENV = f"{BASE}.wara_task_cfg"

gym.register(
    id=agxcave_task_id("Wara-Challenge-Joint-Space", version=1),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE_ENV}:WaraJointSpaceActionEnv",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
        "sb3_ppo_cfg_entry_point": f"{BASE}.agents:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Challenge-Task-Space", version=1),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE_ENV}:WaraTaskSpaceActionEnv",
        "teleoperation_cfg_entry_point": f"{BASE}.task_space_pose_teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Lift-Part-Easy-Task-Space", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE}.lift_part_easy_cfg:TaskSpaceActionEnv",
        "teleoperation_cfg_entry_point": f"{BASE}.task_space_pose_teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Lift-Part-Easy-Joint-Space", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE}.lift_part_easy_cfg:JointSpaceActionEnv",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Wara-Lift-Part-Easy-Policy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{BASE}.lift_part_easy_cfg:LiftPartPolicyEnv",
        "teleoperation_cfg_entry_point": f"{BASE}.joint_space_teleoperation_cfg",
        "sb3_ppo_cfg_entry_point": f"{BASE}.agents:sb3_ppo_cfg.yaml",
    },
)
