import gymnasium as gym


gym.register(
    id="AgxCave-Forwarder-navigation-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.forwarder_navigate_cfg:NavigateEnvCfg",
    },
)


gym.register(
    id="AgxCave-Forwarder-grasping-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.log_grasping_cfg:LogGraspingEnvCfg",
    },
)
