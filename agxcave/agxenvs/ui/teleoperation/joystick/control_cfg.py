from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..control_cfg import TeleoperationControlCfg
from .control import JoystickControl
from .mapping_cfg import (
    JoystickMappingCfg,
    JoystickScalarAnalogMappingCfg,
    JoystickScalarButtonMappingCfg,
    JoystickScalarHatMappingCfg,
)


@configclass
class JoystickControlCfg(TeleoperationControlCfg):
    """Configuration for joystick/gamepad teleoperation."""

    class_type: type[JoystickControl] = JoystickControl  # pyright: ignore[reportIncompatibleVariableOverride]

    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg

    scalar_mappings: dict[str, JoystickMappingCfg] = MISSING

    def __post_init__(self):
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, JoystickMappingCfg):
                raise TypeError(f"Joystick mapping {name} is not a scalar mapping.")
