# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
from __future__ import annotations

from typing import TYPE_CHECKING

# 1. Directly import the classes we might need to build.
from .cartesian_joystick_control import CartesianJoystickControl
from .keyboard_control import KeyboardControl
from .joystick_control import JoystickControl
from .teleop_cfg import CartesianJoystickControlCfg

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .teleop_base import TeleopDeviceBase


def build_teleop(env: ManagerBasedEnv, mode: str, cfg) -> TeleopDeviceBase:
    if mode == "keyboard":
        return KeyboardControl(env, cfg)
    elif mode == "joystick":
        if isinstance(cfg, CartesianJoystickControlCfg):
            return CartesianJoystickControl(env, cfg)
        return JoystickControl(env, cfg)
    else:
        raise ValueError(f"Unknown tele-operation mode: {mode}")
