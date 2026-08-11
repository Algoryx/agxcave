import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from . import mdp
from .lift_env_cfg import *
from .config import *


BASE = "agxcave.agxtasks.manipulation.lift"
FRANKA_CONFIG = f"{BASE}.config.franka"
GOFA_CONFIG = f"{BASE}.config.gofa"


gym.register(
    id=agxcave_task_id("Lift-Cube-Franka", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{FRANKA_CONFIG}.joint_position_env_cfg:FrankaCubeLiftEnvCfg",
        "sb3_cfg_entry_point": f"{FRANKA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{FRANKA_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{FRANKA_CONFIG}.teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-Franka-Vision", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{FRANKA_CONFIG}.joint_position_env_cfg:FrankaCubeLiftVisionEnvCfg",
        "sb3_cfg_entry_point": f"{FRANKA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{FRANKA_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GOFA_CONFIG}.joint_position_env_cfg:GoFaCubeLiftEnvCfg",
        "sb3_cfg_entry_point": f"{GOFA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{GOFA_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{GOFA_CONFIG}.teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Vision", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GOFA_CONFIG}.joint_position_env_cfg:GoFaCubeLiftVisionEnvCfg",
        "sb3_cfg_entry_point": f"{GOFA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{GOFA_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{GOFA_CONFIG}.teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Task-Space-Pose-Vision", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (f"{GOFA_CONFIG}.joint_position_env_cfg:GoFaCubeLiftTaskSpacePoseVisionEnvCfg"),
        "sb3_cfg_entry_point": f"{GOFA_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{GOFA_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{GOFA_CONFIG}.teleoperation_cfg",
    },
)
