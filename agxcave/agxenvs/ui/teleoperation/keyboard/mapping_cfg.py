from __future__ import annotations

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    BinaryActionMappingCfg,
    CylindricalActionMappingCfg,
    PoseActionMappingCfg,
    PositionActionMappingCfg,
    ScalarActionMappingCfg,
    ScaleModifierMappingCfg,
)
from .keys import Key
from .mapping import (
    KeyboardBinaryActionMapping,
    KeyboardCylindricalActionMapping,
    KeyboardScalarActionMapping,
    KeyboardScaleModifierMapping,
)


@configclass
class KeyboardBinaryActionMappingCfg(BinaryActionMappingCfg):
    """Select and retain +1/-1 with separate keys, ignoring scale modifiers."""

    class_type: type[KeyboardBinaryActionMapping] = KeyboardBinaryActionMapping

    key_positive: Key = MISSING
    """Key selecting +1 (open for binary joint actions)."""
    key_negative: Key = MISSING
    """Key selecting -1 (close for binary joint actions)."""


@configclass
class KeyboardScalarActionMappingCfg(ScalarActionMappingCfg):
    """Configuration for mapping a pair of keys to a scalar action.

    The mapping output starts at 0.0 and is incremented and decremented for each
    press of the increase and decrease keys respectively.
    """

    class_type: type[KeyboardScalarActionMapping] = KeyboardScalarActionMapping

    key_increase: Key = MISSING
    """Key that increments when pressed."""
    key_decrease: Key = MISSING
    """Key that decrement when pressed."""
    min_value: float | None = -1
    """Clamping lower bound. Disabled if None."""
    max_value: float | None = 1
    """Clamping upper bound. Disabled if None."""
    increment: float = 0.1
    """How much to each key should increment or decrement when pressed."""
    hold: bool = False
    """If True, the output is +increment or -increment while a key is held and 0 when released
    (a speed), instead of stepping per press. min_value and max_value do not apply."""


@configclass
class KeyboardPositionActionMappingCfg(PositionActionMappingCfg):
    """Configuration for mapping three scalar mappings to a position action.

    Each scalar mappings controls one degree of freedom.
    """

    # Override with specialized types.
    x: KeyboardScalarActionMappingCfg = MISSING
    y: KeyboardScalarActionMappingCfg = MISSING
    z: KeyboardScalarActionMappingCfg = MISSING

    def __post_init__(self):
        if not isinstance(self.x, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for x is not a keyboard scalar mapping.")
        if not isinstance(self.y, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for y is not a keyboard scalar mapping.")
        if not isinstance(self.z, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for z is not a keyboard scalar mapping.")


@configclass
class KeyboardCylindricalActionMappingCfg(CylindricalActionMappingCfg):
    """Map keyboard inputs to cylindrical position offsets or velocities."""

    class_type: type[KeyboardCylindricalActionMapping] = KeyboardCylindricalActionMapping

    r: KeyboardScalarActionMappingCfg = MISSING
    theta: KeyboardScalarActionMappingCfg = MISSING
    z: KeyboardScalarActionMappingCfg = MISSING

    def __post_init__(self):
        if not isinstance(self.r, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for r is not a keyboard scalar mapping.")
        if not isinstance(self.theta, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for theta is not a keyboard scalar mapping.")
        if not isinstance(self.z, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for z is not a keyboard scalar mapping.")


@configclass
class KeyboardPoseActionMappingCfg(PoseActionMappingCfg):
    """Configuration for mapping six scalar mappings to a pose action.

    Each scalar mappings controls one degree of freedom.
    """

    # Override with specialized types.
    x: KeyboardScalarActionMappingCfg = MISSING
    y: KeyboardScalarActionMappingCfg = MISSING
    z: KeyboardScalarActionMappingCfg = MISSING
    rot_x: KeyboardScalarActionMappingCfg = MISSING
    rot_y: KeyboardScalarActionMappingCfg = MISSING
    rot_z: KeyboardScalarActionMappingCfg = MISSING

    def __post_init__(self):
        if not isinstance(self.x, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for x-position is not a keyboard scalar mapping.")
        if not isinstance(self.y, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for y-position is not a keyboard scalar mapping.")
        if not isinstance(self.z, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for z-position is not a keyboard scalar mapping.")

        if not isinstance(self.rot_x, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for x-rotation is not a keyboard scalar mapping.")
        if not isinstance(self.rot_y, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for y-rotation is not a keyboard scalar mapping.")
        if not isinstance(self.rot_z, KeyboardScalarActionMappingCfg):
            raise TypeError("Mapping for z-rotation is not a keyboard scalar mapping.")


@configclass
class KeyboardScaleModifierMappingCfg(ScaleModifierMappingCfg):
    """Configuration for mapping a key to a scale factor.

    The scale factor, while active, scales the values of all action mappings.
    """

    class_type: type[KeyboardScaleModifierMapping] = KeyboardScaleModifierMapping

    key: Key = MISSING
    """Key mapped to the modifier."""
