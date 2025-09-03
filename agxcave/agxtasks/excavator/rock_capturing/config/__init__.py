import gymnasium as gym
from .agents import *

gym.register(
    id="AgxCave-Rock-Capturing-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_cfg:RockCapturingEnvCfg",
        "sb3_cfg_entry_point": f"{__name__}.agents:sb3_ppo_cfg.yaml",
        "saferl_cfg_entry_point": f"{__name__}.agents.saferl_ppo_cfg:BasePPORunnerCfg",
        "teleoperation_cfg_entry_point": f"{__name__}.agents.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Rock-Capturing-Easy-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_cfg:RockCapturingEasyEnvCfg",
        "sb3_cfg_entry_point": f"{__name__}.agents:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": f"{__name__}.agents.teleoperation_cfg",
        },
)

gym.register(
    id="AgxCave-Rock-Capturing-Vision-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_cfg:RockCapturingVisionEnvCfg",
        "teleoperation_cfg_entry_point": f"{__name__}.agents.teleoperation_cfg",
        },
)
