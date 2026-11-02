import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id
from .log_grasping import *
from .navigation import *

BASE = "agxcave.agxtasks.forwarder"
NAVIG_CONFIG = f"{BASE}.navigation.config"
GRASP_CONFIG = f"{BASE}.log_grasping.config"

gym.register(
    id=agxcave_task_id("Forwarder-Navigation", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{NAVIG_CONFIG}.navigation_cfg:NavigationEnvCfg",
        "sb3_cfg_entry_point": f"{NAVIG_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{NAVIG_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{NAVIG_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Forwarder-Navigation-RigidTerrain", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{NAVIG_CONFIG}.navigation_cfg:RigidTerrainNavigationEnvCfg",
        "sb3_cfg_entry_point": f"{NAVIG_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{NAVIG_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{NAVIG_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Forwarder-Grasping", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GRASP_CONFIG}.log_grasping_cfg:LogGraspingEnvCfg",
        "sb3_cfg_entry_point": f"{GRASP_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{GRASP_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{GRASP_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Forwarder-Grasping-Boom-Tip-Control", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{GRASP_CONFIG}.log_grasping_cfg:LogGraspingBoomTipControlEnvCfg",
        "teleoperation_cfg_entry_point": f"{GRASP_CONFIG}.boom_tip_teleoperation_cfg",
    },
)
