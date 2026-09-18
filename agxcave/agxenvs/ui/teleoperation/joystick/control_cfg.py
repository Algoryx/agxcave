from __future__ import annotations

from typing import Literal, TypeAlias

from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import JoystickControl
from .mapping_cfg import (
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
    JoystickPoseActionMappingCfg | JoystickPositionActionMappingCfg | JoystickScalarActionMappingCfg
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
    ScalarActionButtonMappingCfg = JoystickScalarActionButtonMappingCfg
    ScalarActionHatMappingCfg = JoystickScalarActionHatMappingCfg
    ScalarActionThumbstickMappingCfg = JoystickScalarActionThumbstickMappingCfg
    ScalarActionTriggerMappingCfg = JoystickScalarActionTriggerMappingCfg
    ScaleModifierMappingCfg = JoystickScaleModifierMappingCfg

    # Override with specialized types.
    action_mappings: dict[str, JoystickActionMappingCfg] = {}
    modifier_mappings: dict[str, ScaleModifierMappingCfg] = {}

    joystick_naming_convention: NamingConvention = "Playstation 5"
    """Naming convention used by error and help messages."""

    override_close_button_index: int | None = None
    """Override the button used to close the application.

    pygame is used for gamepad/joystick input. If the gamepad is not recognized
    pygame it is unclear how buttons are mapped. If the reserved button is
    mapped to an input you want to use, you can rebind it here, selecting the
    button index/id used by pygame.joystick.
    """
    override_terminate_episode_button_index: int | None = None
    """Override the button used to terminate the episode.

    pygame is used for gamepad/joystick input. If the gamepad is not recognized
    pygame it is unclear how buttons are mapped. If the reserved button is
    mapped to an input you want to use, you can rebind it here, selecting the
    button index/id used by pygame.joystick.
    """

    def __post_init__(self):
        super().__post_init__()

        # Ensure mappings are declared correctly.
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, JoystickActionMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, JoystickScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a joystick modifier mapping.")
