from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    PoseMappingCfg,
    PositionMappingCfg,
    ScalarMappingCfg,
    ScaleModifierMappingCfg,
)
from .buttons import RESERVED_BUTTONS, get_button_names
from .mapping import (
    JoystickPoseMapping,
    JoystickPositionMapping,
    JoystickScalarAnalogMapping,
    JoystickScalarButtonMapping,
    JoystickScalarHatMapping,
    JoystickScaleModifierMapping,
)


@configclass
class JoystickScalarMappingCfg(ScalarMappingCfg):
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

    button_increase: int = MISSING
    button_decrease: int = MISSING
    magnitude: float = 1.0
    is_latching: bool = False
    """If true, latches the latest pressed state."""

    def __post_init__(self):
        # Prevent mapping reserved buttons.
        for button in RESERVED_BUTTONS:
            if button in (self.button_increase, self.button_decrease):
                raise ValueError(
                    f"Cannot map the reserved button '{get_button_names()[button]}' (button {button}) for teleoperation."
                )


@configclass
class JoystickPositionMappingCfg(PositionMappingCfg):
    """Configuration for mapping three axes to a position.

    Each mapping controls one degree of freedom.
    """

    class_type: type[JoystickPositionMapping] = JoystickPositionMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    y: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    z: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        if not isinstance(self.x, JoystickScalarMappingCfg):
            raise TypeError("Mapping for x is not a joystick scalar mapping.")
        if not isinstance(self.y, JoystickScalarMappingCfg):
            raise TypeError("Mapping for y is not a joystick scalar mapping.")
        if not isinstance(self.z, JoystickScalarMappingCfg):
            raise TypeError("Mapping for z is not a joystick scalar mapping.")


@configclass
class JoystickPoseMappingCfg(PoseMappingCfg):
    """Configuration for mapping six axes to a pose.

    Each mapping controls one degree of freedom.
    """

    class_type: type[JoystickPoseMapping] = JoystickPoseMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    pos_x: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    pos_y: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    pos_z: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    rot_x: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    rot_y: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    rot_z: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        if not isinstance(self.pos_x, JoystickScalarMappingCfg):
            raise TypeError("Mapping for x-position is not a joystick scalar mapping.")
        if not isinstance(self.pos_y, JoystickScalarMappingCfg):
            raise TypeError("Mapping for y-position is not a joystick scalar mapping.")
        if not isinstance(self.pos_z, JoystickScalarMappingCfg):
            raise TypeError("Mapping for z-position is not a joystick scalar mapping.")

        if not isinstance(self.rot_x, JoystickScalarMappingCfg):
            raise TypeError("Mapping for x-rotation is not a joystick scalar mapping.")
        if not isinstance(self.rot_y, JoystickScalarMappingCfg):
            raise TypeError("Mapping for y-rotation is not a joystick scalar mapping.")
        if not isinstance(self.rot_z, JoystickScalarMappingCfg):
            raise TypeError("Mapping for z-rotation is not a joystick scalar mapping.")


@configclass
class JoystickScaleModifierMappingCfg(ScaleModifierMappingCfg):
    """Configuration for mapping a button to a scale modifier.

    The modifier, while active, scales the values of all scalar mappings.
    """

    class_type: type[JoystickScaleModifierMapping] = JoystickScaleModifierMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    button: int = MISSING

    def __post_init__(self):
        # Prevent mapping reserved buttons.
        for button in RESERVED_BUTTONS:
            if button == self.button:
                raise ValueError(
                    f"Cannot map the reserved button '{get_button_names()[button]}' (button {button}) for teleoperation."
                )
