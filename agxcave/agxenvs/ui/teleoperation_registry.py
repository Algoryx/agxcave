from __future__ import annotations

from typing import TYPE_CHECKING

from .teleoperation.keyboard.control import KeyboardControl
from .teleoperation.joystick.control import JoystickControl

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .teleoperation.control import TeleoperationControl


# TODO: Replace with use of class_type.
def build_teleop(env: ManagerBasedEnv, mode: str, cfg) -> TeleoperationControl:
    if mode == "keyboard":
        return KeyboardControl(env, cfg)
    elif mode == "joystick":
        return JoystickControl(env, cfg)
    else:
        raise ValueError(f"Unknown tele-operation mode: {mode}")
