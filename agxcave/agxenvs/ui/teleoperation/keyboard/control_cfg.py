from __future__ import annotations

from typing import override

from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import (
    KeyboardPoseMappingCfg,
    KeyboardPositionMappingCfg,
    KeyboardScalarMappingCfg,
    KeyboardScaleModifierMappingCfg,
)


@configclass
class KeyboardControlCfg(TeleoperationControlCfg):
    """Configuration for keyboard teleoperation."""

    # Expose mapping configs for easy access.
    PoseMappingCfg = KeyboardPoseMappingCfg
    PositionMappingCfg = KeyboardPositionMappingCfg
    ScalarMappingCfg = KeyboardScalarMappingCfg
    ScaleModifierMappingCfg = KeyboardScaleModifierMappingCfg

    action_mappings: dict[str, KeyboardPoseMappingCfg | KeyboardPositionMappingCfg | KeyboardScalarMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    modifier_mappings: dict[str, KeyboardScaleModifierMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    @override
    def class_type(self) -> type[KeyboardControl]:
        return KeyboardControl

    def __post_init__(self):
        super().__post_init__()

        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, KeyboardScalarMappingCfg | KeyboardPositionMappingCfg | KeyboardPoseMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, KeyboardScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard modifier mapping.")
