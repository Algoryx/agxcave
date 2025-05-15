import gymnasium as gym
from .agents import *

gym.register(
    id="Isaac-Reach-UR10-v0",
    entry_point="agxcave.envs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_cfg:ExcavatorRockCapturingEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ExcavatorRockCapturingSKRLRunnerCfg",
    },
)
