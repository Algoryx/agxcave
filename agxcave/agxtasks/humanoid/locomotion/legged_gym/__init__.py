import gymnasium as gym

from agxcave.agxtasks.registry import agxcave_task_id

from .config import *

BASE = "agxcave.agxtasks.humanoid.locomotion.legged_gym"
CONFIG = f"{BASE}.config"
COMMAND_PLAY_CFG = f"{BASE}.command_play_cfg:CommandPlayCfg"
ENV_CFG = f"{CONFIG}.locomotion_cfg:LocomotionEnvCfg"


def _register_locomotion_task(task_id: str, agent_cfg: str) -> None:
    gym.register(
        id=task_id,
        entry_point="agxcave.agxenvs:ManagerBasedEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": ENV_CFG,
            "sb3_cfg_entry_point": f"{CONFIG}.agents:{agent_cfg}",
            "command_play_cfg_entry_point": COMMAND_PLAY_CFG,
        },
    )


for num_envs in (12, 16, 48, 64, 96, 192):
    _register_locomotion_task(
        task_id=agxcave_task_id(f"UnitreeH1-Locomotion-{num_envs}", version=0),
        agent_cfg=f"sb3_ppo_h1_{num_envs}.yaml",
    )

# Temporary legacy alias for showing the existing 192-env trained model.
_register_locomotion_task(
    task_id=agxcave_task_id("UnitreeH1-Locomotion-Threadripper192", version=0),
    agent_cfg="sb3_ppo_h1_192_legacy_threadripper.yaml",
)
