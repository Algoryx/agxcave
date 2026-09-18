from __future__ import annotations

from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    PoseActionMappingCfg,
    PositionActionMappingCfg,
    ScalarActionMappingCfg,
    ScaleModifierMappingCfg,
)
from .axes import AnalogAxis
from .buttons import Button
from .mapping import (
    JoystickPoseMapping,
    JoystickPositionActionMapping,
    JoystickScalarActionAnalogMapping,
    JoystickScalarActionButtonMapping,
    JoystickScalarActionHatMapping,
    JoystickScaleModifierMapping,
)


@configclass
class JoystickScalarActionMappingCfg(ScalarActionMappingCfg):
    """Base configuration for joystick/gamepad mapping to a scalar action."""

    magnitude: float = 1.0
    """Scales the default range of the mapping input."""


@configclass
class JoystickScalarActionAnalogMappingCfg(JoystickScalarActionMappingCfg):
    """Configuration for mapping an analog axis to a scalar action.

    All axes produce continuous values in the range [-1.0, 1.0] before scaling,
    but the resting value differ, with thumbsticks resting at 0.0 and triggers
    at -1.0. NOTE: The axis will be interpreted as either a thumbstick axis or a
    trigger based on the resting value, measured at initialization. Trigger
    output is remapped to [0.0, -1.0] before scaling to ensure that no input
    results in no output.
    """

    class_type: type[JoystickScalarActionAnalogMapping] = JoystickScalarActionAnalogMapping

    axis: AnalogAxis = MISSING
    """Index of the analog axis.

    E.g., 0/1 for left stick horizontal/vertical, etc.

    NOTE: May differ depending on device, operating system and/or drivers.
    """
    thumbstick_deadzone: float = 0.1
    """Values with magnitude smaller than the deadzone are truncated to zero.

    Used to cancel the effects of stick drift.

    NOTE: Only applied to thumbsticks, not triggers.
    """

    is_inverted: bool = False
    """If True, inverts the sign of the mapping output."""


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
    """Index of the button that applies a positive value when active."""
    button_negative: Button = MISSING
    """Index of the button that applies a negative value when active."""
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
