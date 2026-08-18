from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .mapping_cfg import (
    JoystickMappingCfg,
    JoystickScalarAnalogMappingCfg,
    JoystickScalarButtonMappingCfg,
    JoystickScalarHatMappingCfg,
)


@configclass
class JoystickControlCfg:
    """Configuration for joystick/gamepad teleoperation."""

    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg

    scalar_mappings: dict[str, JoystickMappingCfg] = MISSING

    def __post_init__(self):
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, JoystickMappingCfg):
                raise TypeError(f"Joystick mapping {name} is not a scalar mapping.")
