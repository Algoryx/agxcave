import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id
from .lift import *


BASE = "agxcave.agxtasks.GoFa"
LIFT_CONFIG = f"{BASE}.lift.config"


gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LIFT_CONFIG}.lift_cfg:GoFaCubeLiftPositionEnvCfg",
        "sb3_cfg_entry_point": f"{LIFT_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{LIFT_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        "scripted_control_cfg_entry_point": f"{BASE}.scripted_control_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Position", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LIFT_CONFIG}.lift_cfg:GoFaCubeLiftPositionEnvCfg",
        "sb3_cfg_entry_point": f"{LIFT_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{LIFT_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        "scripted_control_cfg_entry_point": f"{BASE}.scripted_control_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Velocity", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LIFT_CONFIG}.lift_cfg:GoFaCubeLiftVelocityEnvCfg",
        "sb3_cfg_entry_point": f"{LIFT_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{LIFT_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Torque", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LIFT_CONFIG}.lift_cfg:GoFaCubeLiftTorqueEnvCfg",
        "sb3_cfg_entry_point": f"{LIFT_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{LIFT_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id=agxcave_task_id("Lift-Cube-GoFa-Position-Vision", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{LIFT_CONFIG}.lift_vision_cfg:LiftPositionVisionEnvCfg",
        "sb3_cfg_entry_point": f"{LIFT_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{LIFT_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)
