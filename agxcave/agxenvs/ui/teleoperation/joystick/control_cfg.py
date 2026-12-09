from __future__ import annotations

from typing import Literal, TypeAlias

from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import JoystickControl
from .buttons import Button
from .fallback_input_map_cfg import JoystickFallbackInputMapCfg
from .mapping_cfg import (
    JoystickBinaryActionMappingCfg,
    JoystickCylindricalActionMappingCfg,
    JoystickPoseActionMappingCfg,
    JoystickPositionActionMappingCfg,
    JoystickScalarActionMappingCfg,
    JoystickScalarActionButtonMappingCfg,
    JoystickScalarActionHatMappingCfg,
    JoystickScalarActionThumbstickMappingCfg,
    JoystickScalarActionTriggerMappingCfg,
    JoystickScaleModifierMappingCfg,
)

JoystickActionMappingCfg: TypeAlias = (
    JoystickPoseActionMappingCfg
    | JoystickPositionActionMappingCfg
    | JoystickCylindricalActionMappingCfg
    | JoystickScalarActionMappingCfg
    | JoystickBinaryActionMappingCfg
)

NamingConvention = Literal["Xbox 360", "Xbox Series X", "Playstation 4", "Playstation 5"]


@configclass
class JoystickControlCfg(TeleoperationControlCfg):
    """Configuration for joystick/gamepad teleoperation."""

    class_type: type[JoystickControl] = JoystickControl

    # Expose the mapping configurations. Reduces the number of imports needed by
    # the user.
    PoseActionMappingCfg = JoystickPoseActionMappingCfg
    PositionActionMappingCfg = JoystickPositionActionMappingCfg
    CylindricalActionMappingCfg = JoystickCylindricalActionMappingCfg
    ScalarActionButtonMappingCfg = JoystickScalarActionButtonMappingCfg
    BinaryActionMappingCfg = JoystickBinaryActionMappingCfg
    ScalarActionHatMappingCfg = JoystickScalarActionHatMappingCfg
    ScalarActionThumbstickMappingCfg = JoystickScalarActionThumbstickMappingCfg
    ScalarActionTriggerMappingCfg = JoystickScalarActionTriggerMappingCfg
    ScaleModifierMappingCfg = JoystickScaleModifierMappingCfg
    FallbackInputMapCfg = JoystickFallbackInputMapCfg

    # Override with specialized types.
    action_mappings: dict[str, JoystickActionMappingCfg] = {}
    modifier_mappings: dict[str, ScaleModifierMappingCfg] = {}

    joystick_naming_convention: NamingConvention = "Playstation 5"
    """Naming convention used by error and help messages."""

    fallback_input_map: FallbackInputMapCfg | None = None
    """Input mapping for an unsupported device."""

    pause_button: Button | None = None
    """Optional pause/resume button, reserved from action and modifier mappings."""

    def __post_init__(self):
        super().__post_init__()

        # Ensure mappings are declared correctly.
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, JoystickActionMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, JoystickScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick modifier mapping.")
