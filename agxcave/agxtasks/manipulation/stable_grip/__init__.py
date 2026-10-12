import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

gym.register(
    id=agxcave_task_id("Stable-Grip-Schunk-EGU60", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "agxcave.agxtasks.manipulation.stable_grip.env_cfg:StableGripEnvCfg",
        "sb3_cfg_entry_point": "agxcave.agxtasks.manipulation.stable_grip.agents:sb3_ppo_cfg.yaml",
    },
)
