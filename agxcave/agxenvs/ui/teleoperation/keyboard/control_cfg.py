from __future__ import annotations

from typing import TypeAlias

from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import (
    KeyboardBinaryActionMappingCfg,
    KeyboardCylindricalActionMappingCfg,
    KeyboardPoseActionMappingCfg,
    KeyboardPositionActionMappingCfg,
    KeyboardScalarActionMappingCfg,
    KeyboardScaleModifierMappingCfg,
)

KeyboardActionMappingCfg: TypeAlias = (
    KeyboardPoseActionMappingCfg
    | KeyboardPositionActionMappingCfg
    | KeyboardCylindricalActionMappingCfg
    | KeyboardScalarActionMappingCfg
    | KeyboardBinaryActionMappingCfg
)


@configclass
class KeyboardControlCfg(TeleoperationControlCfg):
    """Configuration for keyboard teleoperation."""

    class_type: type[KeyboardControl] = KeyboardControl

    # Expose the mapping configurations. Reduces the number of imports needed by
    # the user.
    PoseActionMappingCfg = KeyboardPoseActionMappingCfg
    PositionActionMappingCfg = KeyboardPositionActionMappingCfg
    CylindricalActionMappingCfg = KeyboardCylindricalActionMappingCfg
    ScalarActionMappingCfg = KeyboardScalarActionMappingCfg
    BinaryActionMappingCfg = KeyboardBinaryActionMappingCfg
    ScaleModifierMappingCfg = KeyboardScaleModifierMappingCfg

    # Override with specialized types.
    action_mappings: dict[str, KeyboardActionMappingCfg] = {}
    modifier_mappings: dict[str, ScaleModifierMappingCfg] = {}

    def __post_init__(self):
        super().__post_init__()

        # Ensure mappings are declared correctly.
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, KeyboardActionMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, KeyboardScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard modifier mapping.")
