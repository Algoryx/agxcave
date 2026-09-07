from __future__ import annotations

from typing import override

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import (
    PoseMappingCfg,
    PositionMappingCfg,
    ScalarMappingCfg,
    ScaleModifierMappingCfg,
)
from .keys import Key
from .mapping import (
    KeyboardScalarKeyMapping,
    KeyboardScaleModifierKeyMapping,
)


@configclass
class KeyboardScalarMappingCfg(ScalarMappingCfg):
    """Configuration for mapping a pair of keys to a scalar action.

    The mapping output starts at 0.0 and is incremented and decremented for each
    press of the increase and decrease keys respectively.
    """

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

    @property
    @override
    def class_type(self) -> type[KeyboardScalarKeyMapping]:
        return KeyboardScalarKeyMapping


@configclass
class KeyboardPositionMappingCfg(PositionMappingCfg[KeyboardScalarMappingCfg]):
    """Configuration for mapping three scalar mappings to a position action.

    Each scalar mappings controls one degree of freedom.
    """

    def __post_init__(self):
        if not isinstance(self.x, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for x is not a keyboard scalar mapping.")
        if not isinstance(self.y, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for y is not a keyboard scalar mapping.")
        if not isinstance(self.z, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for z is not a keyboard scalar mapping.")


@configclass
class KeyboardPoseMappingCfg(PoseMappingCfg[KeyboardScalarMappingCfg]):
    """Configuration for mapping six scalar mappings to a pose action.

    Each scalar mappings controls one degree of freedom.
    """

    def __post_init__(self):
        if not isinstance(self.x, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for x-position is not a keyboard scalar mapping.")
        if not isinstance(self.y, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for y-position is not a keyboard scalar mapping.")
        if not isinstance(self.z, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for z-position is not a keyboard scalar mapping.")

        if not isinstance(self.rot_x, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for x-rotation is not a keyboard scalar mapping.")
        if not isinstance(self.rot_y, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for y-rotation is not a keyboard scalar mapping.")
        if not isinstance(self.rot_z, KeyboardScalarMappingCfg):
            raise TypeError("Mapping for z-rotation is not a keyboard scalar mapping.")


@configclass
class KeyboardScaleModifierMappingCfg(ScaleModifierMappingCfg):
    """Configuration for mapping a key to a scale factor.

    The scale factor, while active, scales the values of all action mappings.
    """

    key: Key = MISSING
    """Key mapped to the modifier."""

    @property
    @override
    def class_type(self) -> type[KeyboardScaleModifierKeyMapping]:
        return KeyboardScaleModifierKeyMapping
