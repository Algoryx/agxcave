import gymnasium as gym
from .rock_capturing import *
from .trenching import *
from .reaching import *


# wherever you register
BASE = "agxcave.agxtasks.excavator"
ROCK_CONFIG = f"{BASE}.rock_capturing.config"
TRENCH_CONFIG = f"{BASE}.trenching.config"
REACH_CONFIG = f"{BASE}.reaching.config"

gym.register(
    id="AgxCave-Rock-Capturing-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_cfg:RockCapturingEnvCfg",
        "sb3_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{ROCK_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Rock-Capturing-Easy-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_easy_cfg:RockCapturingEasyEnvCfg",
        "sb3_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{ROCK_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Rock-Capturing-Easy-v1",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_easy_cfg:RockCapturingEasy2EnvCfg",
        "sb3_cfg_entry_point": f"{ROCK_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)


gym.register(
    id="AgxCave-Rock-Capturing-Vision-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ROCK_CONFIG}.rock_capturing_vision_cfg:RockCapturingVisionEnvCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Trenching-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_cfg:TrenchingEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Trenching-Easy-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_easy_cfg:TrenchingEasyEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Trenching-Test-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_test_cfg:TrenchingTestEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Trenching-Basic-Flat-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_basic_flat_cfg:TrenchingBasicFlatEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Trenching-Vision-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_vision_cfg:TrenchingVisionEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Trenching-Vision-Easy-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{TRENCH_CONFIG}.trenching_vision_easy_cfg:TrenchingVisionEasyEnvCfg",
        "sb3_cfg_entry_point": f"{TRENCH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
        },
)


# -- Excavator Reach
gym.register(
    id="AgxCave-Excavator-Reach-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{REACH_CONFIG}.reaching_cfg:ExcavatorReachEnvCfg",
        "sb3_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "saferl_sac_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_sac_cfg:BaseSACRunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id="AgxCave-Excavator-Reach-Easy-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{REACH_CONFIG}.reaching_cfg:ExcavatorReachEasyEnvCfg",
        "sb3_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "saferl_sac_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_sac_cfg:BaseSACRunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)

gym.register(
    id="AgxCave-Excavator-Reach-3d-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{REACH_CONFIG}.reaching_cfg:ExcavatorReachEnvCfg",
        "sb3_cfg_entry_point": f"{REACH_CONFIG}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{REACH_CONFIG}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{BASE}.teleoperation_cfg",
    },
)
