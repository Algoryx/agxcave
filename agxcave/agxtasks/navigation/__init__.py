import gymnasium as gym


gym.register(
    id="Forwarder-navigate-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.forwarder_navigate_cfg:NavigateEnvCfg",
    },
)
