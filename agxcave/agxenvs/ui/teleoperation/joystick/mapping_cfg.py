from __future__ import annotations

from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    BinaryActionMappingCfg,
    CylindricalActionMappingCfg,
    PoseActionMappingCfg,
    PositionActionMappingCfg,
    ScalarActionMappingCfg,
    ScaleModifierMappingCfg,
)
from .buttons import Button
from .mapping import (
    JoystickBinaryActionMapping,
    JoystickCylindricalActionMapping,
    JoystickPoseMapping,
    JoystickPositionActionMapping,
    JoystickScalarActionButtonMapping,
    JoystickScalarActionHatMapping,
    JoystickScalarActionThumbstickMapping,
    JoystickScalarActionTriggerMapping,
    JoystickScaleModifierMapping,
)
from .thumbsticks import ThumbstickAxis


@configclass
class JoystickBinaryActionMappingCfg(BinaryActionMappingCfg):
    """Select and retain +1/-1 with separate buttons, ignoring scale modifiers."""

    class_type: type[JoystickBinaryActionMapping] = JoystickBinaryActionMapping

    button_positive: Button = MISSING
    """Button selecting +1 (open for binary joint actions)."""
    button_negative: Button = MISSING
    """Button selecting -1 (close for binary joint actions)."""


@configclass
class JoystickScalarActionMappingCfg(ScalarActionMappingCfg):
    """Base configuration for joystick/gamepad mapping to a scalar action."""

    magnitude: float = 1.0
    """Scales the default range of the mapping input."""


@configclass
class JoystickScalarActionThumbstickMappingCfg(JoystickScalarActionMappingCfg):
    """Configuration for mapping a thumbstick axis to a scalar action.

    Thumbstick axes produce continuous values in the range [-1.0, 1.0] before
    scaling, and resting near 0.0, how close to 0.0 depending on stick drift.
    """

    class_type: type[JoystickScalarActionThumbstickMapping] = JoystickScalarActionThumbstickMapping

    axis: ThumbstickAxis = MISSING
    """Analog axis to use. Each thumbstick has two axes."""
    deadzone: float = 0.1
    """Values with magnitude smaller than the deadzone are truncated to zero.

    Used to cancel the effects of stick drift.
    """

    is_inverted: bool = False
    """If True, inverts the sign of the output."""


@configclass
class JoystickScalarActionTriggerMappingCfg(JoystickScalarActionMappingCfg):
    """Configuration for mapping the two triggers to a scalar action.

    One trigger applies, before scaling, contributes to the output with a
    positive value up to +1.0 and the other a negative value down to -1.0. The
    final output is the sum of both trigger contributions.
    """

    class_type: type[JoystickScalarActionTriggerMapping] = JoystickScalarActionTriggerMapping

    is_right_positive: bool = True
    """Specifies which trigger applies a positive value.

    If True the left trigger applies a negative value and the right a positive.
    If False the behavior is flipped.
    """


@configclass
class JoystickScalarActionHatMappingCfg(JoystickScalarActionMappingCfg):
    """Configuration for mapping a D-pad axis to a scalar action.

    The output before scaling is 0.0 at rest, otherwise either -1.0 or 1.0.
    """

    class_type: type[JoystickScalarActionHatMapping] = JoystickScalarActionHatMapping

    axis: Literal["x", "y"] = MISSING
    """"x" for the horizontal part of the D-pad, else "y" for the vertical."""


@configclass
class JoystickScalarActionButtonMappingCfg(JoystickScalarActionMappingCfg):
    """Configuration for mapping a pair of buttons to a scalar action.

    Before scaling, the output is the sum of the values of the two buttons,
    where the increase and decrease buttons output +1.0 and -1.0 respectively,
    if active.
    """

    class_type: type[JoystickScalarActionButtonMapping] = JoystickScalarActionButtonMapping

    button_positive: Button = MISSING
    """The button that applies a positive value when active."""
    button_negative: Button = MISSING
    """The button that applies a negative value when active."""
    mode: Literal["hold", "toggle"] = "hold"
    """Specifies the latching behavior of the buttons.

    - `hold`: the button is only active while held pressed.
    - `toggle`: the button state is inverted on each press.
    """


@configclass
class JoystickPositionActionMappingCfg(PositionActionMappingCfg):
    """Configuration for mapping three scalar mappings to a position action.

    Each scalar mapping controls one degree of freedom.
    """

    class_type: type[JoystickPositionActionMapping] = JoystickPositionActionMapping

    # Override with specialized types.
    x: JoystickScalarActionMappingCfg = MISSING
    y: JoystickScalarActionMappingCfg = MISSING
    z: JoystickScalarActionMappingCfg = MISSING

    def __post_init__(self):
        if not isinstance(self.x, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for x is not a joystick scalar mapping.")
        if not isinstance(self.y, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for y is not a joystick scalar mapping.")
        if not isinstance(self.z, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for z is not a joystick scalar mapping.")


@configclass
class JoystickCylindricalActionMappingCfg(CylindricalActionMappingCfg):
    """Map joystick inputs to cylindrical position offsets or velocities."""

    class_type: type[JoystickCylindricalActionMapping] = JoystickCylindricalActionMapping

    r: JoystickScalarActionMappingCfg = MISSING
    theta: JoystickScalarActionMappingCfg = MISSING
    z: JoystickScalarActionMappingCfg = MISSING

    def __post_init__(self):
        if not isinstance(self.r, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for r is not a joystick scalar mapping.")
        if not isinstance(self.theta, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for theta is not a joystick scalar mapping.")
        if not isinstance(self.z, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for z is not a joystick scalar mapping.")


@configclass
class JoystickPoseActionMappingCfg(PoseActionMappingCfg):
    """Configuration for mapping six scalar mappings to a pose action.

    Each scalar mapping controls one degree of freedom: the first three to a
    position and the remaining to a rotation.
    """

    class_type: type[JoystickPoseMapping] = JoystickPoseMapping

    # Override with specialized types.
    x: JoystickScalarActionMappingCfg = MISSING
    y: JoystickScalarActionMappingCfg = MISSING
    z: JoystickScalarActionMappingCfg = MISSING
    rot_x: JoystickScalarActionMappingCfg = MISSING
    rot_y: JoystickScalarActionMappingCfg = MISSING
    rot_z: JoystickScalarActionMappingCfg = MISSING

    def __post_init__(self):
        if not isinstance(self.x, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for x is not a joystick scalar mapping.")
        if not isinstance(self.y, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for y is not a joystick scalar mapping.")
        if not isinstance(self.z, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for z is not a joystick scalar mapping.")

        if not isinstance(self.rot_x, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for x-rotation is not a joystick scalar mapping.")
        if not isinstance(self.rot_y, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for y-rotation is not a joystick scalar mapping.")
        if not isinstance(self.rot_z, JoystickScalarActionMappingCfg):
            raise TypeError("Mapping for z-rotation is not a joystick scalar mapping.")


@configclass
class JoystickScaleModifierMappingCfg(ScaleModifierMappingCfg):
    """Configuration for mapping a button to a scale factor.

    The scale factor, while active, scales the values of all action mappings.
    """

    class_type: type[JoystickScaleModifierMapping] = JoystickScaleModifierMapping

    button: Button = MISSING
    """Index of the button mapped to the modifier."""
