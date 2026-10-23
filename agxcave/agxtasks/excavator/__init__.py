import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id
from .rock_capturing import *
from .trenching import *
from .reaching import *


# wherever you register
BASE = "agxcave.agxtasks.excavator"
ROCK_CONFIG = f"{BASE}.rock_capturing.config"
TRENCH_CONFIG = f"{BASE}.trenching.config"
REACH_CONFIG = f"{BASE}.reaching.config"

gym.register(
    id=agxcave_task_id("Rock-Capturing", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_cfg:RockCapturingEnvCfg",
        "sb3_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Rock-Capturing-Easy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_easy_cfg:RockCapturingEasyEnvCfg",
        "sb3_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Rock-Capturing-Easy", version=1),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_easy_cfg:RockCapturingEasy2EnvCfg",
        "sb3_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)


gym.register(
    id=agxcave_task_id("Rock-Capturing-Vision", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_vision_cfg:RockCapturingVisionEnvCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Trenching", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_cfg:TrenchingEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Trenching-Easy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_easy_cfg:TrenchingEasyEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Trenching-Test", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_test_cfg:TrenchingTestEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Trenching-Basic-Flat", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_basic_flat_cfg:TrenchingBasicFlatEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Trenching-Vision", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_vision_cfg:TrenchingVisionEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Trenching-Vision-Easy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_vision_easy_cfg:TrenchingVisionEasyEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)


# -- Excavator Reach
gym.register(
    id=agxcave_task_id("Excavator-Reach", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{REACH_CONFIG}.reaching_cfg:ExcavatorReachEnvCfg",
        "sb3_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "saferl_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "saferl_sac_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_sac_cfg:BaseSACRunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Excavator-Reach-Easy", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{REACH_CONFIG}.reaching_cfg:ExcavatorReachEasyEnvCfg",
        "sb3_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "saferl_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "saferl_sac_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_sac_cfg:BaseSACRunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id=agxcave_task_id("Excavator-Reach-3d", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{REACH_CONFIG}.reaching_cfg:ExcavatorReachEnvCfg",
        "sb3_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_ppo_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "sb3_sac_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_sac_cfg.yaml",
        "saferl_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)
