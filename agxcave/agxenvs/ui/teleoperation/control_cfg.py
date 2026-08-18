from agxcave.agxenvs.utils.configclass import configclass
from .joystick.control_cfg import JoystickControlCfg
from .keyboard.control_cfg import KeyboardControlCfg


# TODO: Replace with use of class_type.
@configclass
class TeleoperationDeviceCfg:
    mode: str = "keyboard"  # "keyboard", "joystick", ...
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg | None = None
