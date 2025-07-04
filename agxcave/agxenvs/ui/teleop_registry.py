# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from .teleop_base import TeleopDeviceBase

# 1. Directly import the classes we might need to build.
from .keyboard_control import KeyboardControl
from .joystick_control import JoystickControl


def build_teleop(mode: str, cfg, app=None) -> TeleopDeviceBase:
    if mode == "keyboard":
        return KeyboardControl(cfg, app=app)
    elif mode == "joystick":
        return JoystickControl(cfg, app=app)
    else:
        raise ValueError(f"Unknown tele-operation mode: {mode}")