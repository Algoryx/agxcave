from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    ModifierMappingCfg,
    PoseMappingCfg,
    PositionMappingCfg,
    ScalarMappingCfg,
)
from .keys import RESERVED_KEYS
from .mapping import (
    KeyboardPoseMapping,
    KeyboardPositionMapping,
    KeyboardScalarKeyMapping,
    KeyboardScaleModifierKeyMapping,
)


@configclass
class KeyboardScalarMappingCfg(ScalarMappingCfg):
    """Configuration for mapping a pair of keys to a scalar."""

    class_type: type[KeyboardScalarKeyMapping] = KeyboardScalarKeyMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    key_increase: str | int = MISSING
    key_decrease: str | int = MISSING
    min_value: float | None = -1
    """Clamping lower bound. Disabled if None."""
    max_value: float | None = 1
    """Clamping upper bound. Disabled if None."""
    increment: float = 0.1

    def __post_init__(self):
        # Prevent mapping reserved keys.
        for key in RESERVED_KEYS:
            if key in (self.key_increase, self.key_decrease):
                raise ValueError(f"Cannot map the reserved key '{key}' for teleoperation.")


@configclass
class KeyboardPositionMappingCfg(PositionMappingCfg):
    """Configuration for mapping three pairs of keys to a position.

    Each mapping controls one degree of freedom.
    """

    class_type: type[KeyboardPositionMapping] = KeyboardPositionMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    y: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    z: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        if not isinstance(self.x, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for x is not a keyboard scalar mapping.")
        if not isinstance(self.y, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for y is not a keyboard scalar mapping.")
        if not isinstance(self.z, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for z is not a keyboard scalar mapping.")


@configclass
class KeyboardPoseMappingCfg(PoseMappingCfg):
    """Configuration for mapping six pairs of keys to a pose.

    Each mapping controls one degree of freedom.
    """

    class_type: type[KeyboardPoseMapping] = KeyboardPoseMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    pos_x: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    pos_y: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    pos_z: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    rot_x: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    rot_y: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]
    rot_z: KeyboardScalarMappingCfg = MISSING  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        if not isinstance(self.pos_x, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for x-position is not a keyboard scalar mapping.")
        if not isinstance(self.pos_y, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for y-position is not a keyboard scalar mapping.")
        if not isinstance(self.pos_z, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for z-position is not a keyboard scalar mapping.")

        if not isinstance(self.rot_x, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for x-rotation is not a keyboard scalar mapping.")
        if not isinstance(self.rot_y, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for y-rotation is not a keyboard scalar mapping.")
        if not isinstance(self.rot_z, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for z-rotation is not a keyboard scalar mapping.")


@configclass
class KeyboardScaleModifierMappingCfg(ModifierMappingCfg):
    """Configuration for mapping a key to a scale modifier.

    The modifier, while active, scales the values of all scalar mappings.
    """

    class_type: type[KeyboardScaleModifierKeyMapping] = KeyboardScaleModifierKeyMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    key: str | int = MISSING
