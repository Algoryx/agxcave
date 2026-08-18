from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .buttons import BUTTON_NAMES, RESERVED_BUTTONS
from .mapping import (
    JoystickMapping,
    JoystickScalarAnalogMapping,
    JoystickScalarButtonMapping,
    JoystickScalarHatMapping,
)


@configclass
class JoystickMappingCfg:
    """Base config for joystick/gamepad mapping."""

    class_type: type[JoystickMapping] = JoystickMapping

    doc: str = MISSING


@configclass
class JoystickScalarAnalogMappingCfg(JoystickMappingCfg):
    """Configuration for mapping a thumbstick axis or trigger to a scalar."""

    class_type: type[JoystickScalarAnalogMapping] = JoystickScalarAnalogMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    axis_id: int = MISSING
    magnitude: float = 1.0
    thumbstick_deadzone: float = 0.1
    is_inverted: bool = False


@configclass
class JoystickScalarHatMappingCfg(JoystickMappingCfg):
    """Configuration for mapping a D-pad axis to a scalar."""

    class_type: type[JoystickScalarHatMapping] = JoystickScalarHatMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    hat_axis: Literal["x", "y"] = MISSING
    magnitude: float = 1.0


@configclass
class JoystickScalarButtonMappingCfg(JoystickMappingCfg):
    """Configuration for mapping a pair of buttons to a scalar."""

    class_type: type[JoystickScalarButtonMapping] = JoystickScalarButtonMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    button_positive: int = MISSING
    button_negative: int = MISSING
    magnitude: float = 1.0

    def __post_init__(self):
        # Prevent mapping reserved buttons.
        for button in RESERVED_BUTTONS:
            if button in (self.button_positive, self.button_negative):
                raise ValueError(
                    f"Cannot map the reserved button '{BUTTON_NAMES[button]}' (button {button}) for teleoperation."
                )
