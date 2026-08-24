from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .buttons import ButtonNamingConvention
from .control import JoystickControl
from .mapping_cfg import (
    JoystickPoseMappingCfg,
    JoystickPositionMappingCfg,
    JoystickScalarMappingCfg,
    JoystickScalarAnalogMappingCfg,
    JoystickScalarButtonMappingCfg,
    JoystickScalarHatMappingCfg,
    JoystickScaleModifierButtonMappingCfg,
)


@configclass
class JoystickControlCfg(TeleoperationControlCfg):
    """Configuration for joystick/gamepad teleoperation."""

    class_type: type[JoystickControl] = JoystickControl  # pyright: ignore[reportIncompatibleVariableOverride]

    PoseMappingCfg = JoystickPoseMappingCfg
    PositionMappingCfg = JoystickPositionMappingCfg
    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg
    ScaleModifierButtonMappingCfg = JoystickScaleModifierButtonMappingCfg

    modifier_mappings: dict[str, JoystickScaleModifierButtonMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    pose_mappings: dict[str, JoystickPoseMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    position_mappings: dict[str, JoystickPositionMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    scalar_mappings: dict[str, JoystickScalarMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    button_naming_convention: ButtonNamingConvention = "Playstation 5"

    def __post_init__(self):
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, JoystickScaleModifierButtonMappingCfg):
                raise TypeError(f"Joystick mapping {name} is not a modifier mapping.")
        for name, mapping in self.pose_mappings.items():
            if not isinstance(mapping, JoystickPoseMappingCfg):
                raise TypeError(f"Joystick mapping {name} is not a pose mapping.")
        for name, mapping in self.position_mappings.items():
            if not isinstance(mapping, JoystickPositionMappingCfg):
                raise TypeError(f"Joystick mapping {name} is not a position mapping.")
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, JoystickScalarMappingCfg):
                raise TypeError(f"Joystick mapping {name} is not a scalar mapping.")
