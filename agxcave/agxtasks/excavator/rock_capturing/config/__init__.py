import gymnasium as gym
from .agents import *

gym.register(
    id="Rock-Capturing-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_teleoperation_cfg:RockCapturingCfg"        
        },
)

gym.register(
    id="Rock-Capturing-Keyboard-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_teleoperation_cfg:RockCapturingKeyboardCfg"        
        },
)

gym.register(
    id="Rock-Capturing-Joystick-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rock_capturing_teleoperation_cfg:RockCapturingJoystickCfg"        
        },
)
