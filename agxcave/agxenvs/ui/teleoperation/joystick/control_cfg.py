from __future__ import annotations

from typing import TypeAlias, override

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

JoystickActionMappingCfg: TypeAlias = JoystickPoseMappingCfg | JoystickPositionMappingCfg | JoystickScalarMappingCfg


@configclass
class JoystickControlCfg(TeleoperationControlCfg[JoystickActionMappingCfg, JoystickScaleModifierMappingCfg]):
    """Configuration for joystick/gamepad teleoperation."""

    # Expose the mapping configurations. Reduces the number of imports needed by
    # the user.
    PoseMappingCfg = JoystickPoseMappingCfg
    PositionMappingCfg = JoystickPositionMappingCfg
    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg
    ScaleModifierMappingCfg = JoystickScaleModifierMappingCfg

    joystick_naming_convention: NamingConvention = "Playstation 5"
    """Naming convention used by error and help messages."""

    @property
    @override
    def class_type(self) -> type[JoystickControl]:
        return JoystickControl

    def __post_init__(self):
        super().__post_init__()

        # Ensure mappings are declared correctly.
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, JoystickActionMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, JoystickScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick modifier mapping.")
