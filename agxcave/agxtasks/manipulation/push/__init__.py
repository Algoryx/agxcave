import gymnasium as gym
from .agents import *

gym.register(
    id="RobotPush-v1",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.push_cfg:RobotPushingEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}.skrl_ppo_cfg.yaml",
    },
)