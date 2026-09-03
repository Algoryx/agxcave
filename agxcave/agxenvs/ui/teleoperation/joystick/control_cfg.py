from __future__ import annotations

from typing import override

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

    # Expose mapping configs for easy access.
    PoseMappingCfg = JoystickPoseMappingCfg
    PositionMappingCfg = JoystickPositionMappingCfg
    ScalarAnalogMappingCfg = JoystickScalarAnalogMappingCfg
    ScalarHatMappingCfg = JoystickScalarHatMappingCfg
    ScalarButtonMappingCfg = JoystickScalarButtonMappingCfg
    ScaleModifierMappingCfg = JoystickScaleModifierMappingCfg

    joystick_naming_convention: NamingConvention = "Playstation 5"

    action_mappings: dict[str, JoystickPoseMappingCfg | JoystickPositionMappingCfg | JoystickScalarMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    modifier_mappings: dict[str, JoystickScaleModifierMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    @override
    def class_type(self) -> type[JoystickControl]:
        return JoystickControl

    def __post_init__(self):
        super().__post_init__()

        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, JoystickPoseMappingCfg | JoystickPositionMappingCfg | JoystickScalarMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, JoystickScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick modifier mapping.")
