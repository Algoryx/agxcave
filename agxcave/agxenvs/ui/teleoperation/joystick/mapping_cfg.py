from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    TeleoperationModifierMappingCfg,
    TeleoperationPoseMappingCfg,
    TeleoperationPositionMappingCfg,
    TeleoperationScalarMappingCfg,
)
from .buttons import RESERVED_BUTTONS, get_button_names
from .mapping import (
    JoystickPoseMapping,
    JoystickPositionMapping,
    JoystickScalarAnalogMapping,
    JoystickScalarButtonMapping,
    JoystickScalarHatMapping,
    JoystickScaleModifierButtonMapping,
)


@configclass
class JoystickScalarMappingCfg(TeleoperationScalarMappingCfg):
    """Base config for joystick/gamepad mapping to a scalar."""


@configclass
class JoystickScalarAnalogMappingCfg(JoystickScalarMappingCfg):
    """Configuration for mapping a thumbstick axis or trigger to a scalar."""

    class_type: type[JoystickScalarAnalogMapping] = JoystickScalarAnalogMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    axis_id: int = MISSING
    magnitude: float = 1.0
    thumbstick_deadzone: float = 0.1
    is_inverted: bool = False


@configclass
class JoystickScalarHatMappingCfg(JoystickScalarMappingCfg):
    """Configuration for mapping a D-pad axis to a scalar."""

    class_type: type[JoystickScalarHatMapping] = JoystickScalarHatMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    hat_axis: Literal["x", "y"] = MISSING
    magnitude: float = 1.0


@configclass
class JoystickScalarButtonMappingCfg(JoystickScalarMappingCfg):
    """Configuration for mapping a pair of buttons to a scalar."""

    class_type: type[JoystickScalarButtonMapping] = JoystickScalarButtonMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    button_positive: int = MISSING
    button_negative: int = MISSING
    magnitude: float = 1.0
    is_latching: bool = False
    """If true, latches the latest pressed state."""

    def __post_init__(self):
        # Prevent mapping reserved buttons.
        for button in RESERVED_BUTTONS:
            if button in (self.button_positive, self.button_negative):
                raise ValueError(
                    f"Cannot map the reserved button '{get_button_names()[button]}' (button {button}) for teleoperation."
                )


@configclass
class JoystickPositionMappingCfg(TeleoperationPositionMappingCfg):
    """Configuration for mapping three axes to a position.

    Each mapping controls one degree of freedom.
    """

    class_type: type[JoystickPositionMapping] = JoystickPositionMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: JoystickScalarMappingCfg = MISSING
    y: JoystickScalarMappingCfg = MISSING
    z: JoystickScalarMappingCfg = MISSING


@configclass
class JoystickPoseMappingCfg(TeleoperationPoseMappingCfg):
    """Configuration for mapping six axes to a pose.

    Each mapping controls one degree of freedom.
    """

    class_type: type[JoystickPoseMapping] = JoystickPoseMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    pos_x: JoystickScalarMappingCfg = MISSING
    pos_y: JoystickScalarMappingCfg = MISSING
    pos_z: JoystickScalarMappingCfg = MISSING

    rot_x: JoystickScalarMappingCfg = MISSING
    rot_y: JoystickScalarMappingCfg = MISSING
    rot_z: JoystickScalarMappingCfg = MISSING


@configclass
class JoystickScaleModifierButtonMappingCfg(TeleoperationModifierMappingCfg):
    """Configuration for mapping a button to a scale modifier.

    The modifier, while active, scales the values of all scalar mappings.
    """

    class_type: type[JoystickScaleModifierButtonMapping] = JoystickScaleModifierButtonMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    button: int = MISSING
    mode: Literal["hold", "toggle"] = MISSING
    scaling: float = MISSING
