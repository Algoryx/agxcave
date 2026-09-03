from __future__ import annotations

from typing import Literal, override

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    PoseMappingCfg,
    PositionMappingCfg,
    ScalarMappingCfg,
    ScaleModifierMappingCfg,
)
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

    axis_id: int = MISSING
    magnitude: float = 1.0
    thumbstick_deadzone: float = 0.1
    is_inverted: bool = False

    @property
    @override
    def class_type(self) -> type[JoystickScalarAnalogMapping]:
        return JoystickScalarAnalogMapping


@configclass
class JoystickScalarHatMappingCfg(JoystickScalarMappingCfg):
    """Configuration for mapping a D-pad axis to a scalar."""

    hat_axis: Literal["x", "y"] = MISSING
    magnitude: float = 1.0

    @property
    @override
    def class_type(self) -> type[JoystickScalarHatMapping]:
        return JoystickScalarHatMapping


@configclass
class JoystickScalarButtonMappingCfg(JoystickScalarMappingCfg):
    """Configuration for mapping a pair of buttons to a scalar."""

    button_increase: int = MISSING
    button_decrease: int = MISSING
    magnitude: float = 1.0
    mode: Literal["hold", "toggle"] = "hold"

    @property
    @override
    def class_type(self) -> type[JoystickScalarButtonMapping]:
        return JoystickScalarButtonMapping


@configclass
class JoystickPositionMappingCfg(PositionMappingCfg):
    """Configuration for mapping three axes to a position.

    Each mapping controls one degree of freedom.
    """

    x: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    y: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    z: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    @override
    def class_type(self) -> type[JoystickPositionMapping]:
        return JoystickPositionMapping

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

    rot_x: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    rot_y: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    rot_z: JoystickScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    @override
    def class_type(self) -> type[JoystickPoseMapping]:
        return JoystickPoseMapping

    def __post_init__(self):
        if not isinstance(self.x, JoystickScalarMappingCfg):
            raise TypeError("Mapping for x-position is not a joystick scalar mapping.")
        if not isinstance(self.y, JoystickScalarMappingCfg):
            raise TypeError("Mapping for y-position is not a joystick scalar mapping.")
        if not isinstance(self.z, JoystickScalarMappingCfg):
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

    button: int = MISSING

    @property
    @override
    def class_type(self) -> type[JoystickScaleModifierMapping]:
        return JoystickScaleModifierMapping
