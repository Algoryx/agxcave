from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .buttons import NamingConvention
from .control import JoystickControl
from .mapping_cfg import (
    JoystickPoseMappingCfg,
    JoystickPositionMappingCfg,
    JoystickScalarMappingCfg,
    JoystickScalarAnalogMappingCfg,
    JoystickScalarButtonMappingCfg,
    JoystickScalarHatMappingCfg,
    JoystickScaleModifierMappingCfg,
)


@configclass
class JoystickControlCfg(TeleoperationControlCfg):
    """Configuration for joystick/gamepad teleoperation."""

    class_type: type[JoystickControl] = JoystickControl  # pyright: ignore[reportIncompatibleVariableOverride]

    # Expose mapping configs for easy access.
    PoseMappingCfg = JoystickPoseMappingCfg
    PositionMappingCfg = JoystickPositionMappingCfg
    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg
    ScaleModifierButtonMappingCfg = JoystickScaleModifierMappingCfg

    joystick_naming_convention: NamingConvention = "Playstation 5"

    modifier_mappings: dict[str, JoystickScaleModifierMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    scalar_mappings: dict[str, JoystickScalarMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    task_space_mappings: dict[str, JoystickPositionMappingCfg | JoystickPoseMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        super().__post_init__()

        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, JoystickScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick modifier mapping.")
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, JoystickScalarMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick scalar mapping.")
        for name, mapping in self.task_space_mappings.items():
            if not any((isinstance(mapping, JoystickPoseMappingCfg), isinstance(mapping, JoystickPositionMappingCfg))):
                raise TypeError(f"Mapping {name} is not a joystick task-space mapping.")
