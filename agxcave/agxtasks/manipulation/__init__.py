from .push import *


import gymnasium as gym


gym.register(
    id="Excavate-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.excavate_cfg:ExcavationEnvCfg",
        # "skrl_cfg_entry_point": f"{agents.__name__}.skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="Log-grasping-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.log_grasping_cfg:LogGraspingEnvCfg",
        # "skrl_cfg_entry_point": f"{agents.__name__}.skrl_ppo_cfg.yaml",
    },
)
