import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from . import mdp
from .config import *
from .lift_env_cfg import *

BASE = "agxcave.agxtasks.manipulation.lift"
FRANKA_CONFIG = f"{BASE}.config.franka"
GOFA_CONFIG = f"{BASE}.config.gofa"


gym.register(
    id=agxcave_task_id("Lift-Cube-Franka", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{FRANKA_CONFIG}.joint_position_env_cfg:FrankaCubeLiftEnvCfg",
        "sb3_ppo_cfg_entry_point": f"{FRANKA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{FRANKA_CONFIG}.teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GOFA_CONFIG}.cube_lift_env_cfg:GoFaJointSpaceCubeLiftEnvCfg",
        "sb3_ppo_cfg_entry_point": f"{GOFA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{GOFA_CONFIG}.joint_space_teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Task-Space-Position", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GOFA_CONFIG}.cube_lift_env_cfg:GoFaTaskSpacePositionCubeLiftEnvCfg",
        "sb3_ppo_cfg_entry_point": f"{GOFA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{GOFA_CONFIG}.task_space_position_teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Task-Space-Pose", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GOFA_CONFIG}.cube_lift_env_cfg:GoFaTaskSpacePoseCubeLiftEnvCfg",
        "sb3_ppo_cfg_entry_point": f"{GOFA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{GOFA_CONFIG}.task_space_pose_teleoperation_cfg",
    },
)
