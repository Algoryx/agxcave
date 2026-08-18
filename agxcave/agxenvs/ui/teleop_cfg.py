from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .keyboard_mapping_cfg import KeyboardMappingCfg, KeyboardScalarKeyMappingCfg
from .joystick_mapping_cfg import (
    JoystickMappingCfg,
    JoystickScalarAnalogMappingCfg,
    JoystickScalarButtonMappingCfg,
    JoystickScalarHatMappingCfg,
)


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard control."""

    ScalarKeyMappingCfg = KeyboardScalarKeyMappingCfg

    scalar_mappings: dict[str, KeyboardMappingCfg] = MISSING


@configclass
class JoystickControlCfg:
    """Configuration for joystick/gamepad control."""

    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg

    scalar_mappings: dict[str, JoystickMappingCfg] = MISSING


@configclass
class TeleopDeviceCfg:
    mode: str = "keyboard"  # "keyboard", "joystick", ...
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg | None = None
