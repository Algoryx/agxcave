from __future__ import annotations

from typing import TypeAlias, override

from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import (
    KeyboardPoseActionMappingCfg,
    KeyboardPositionActionMappingCfg,
    KeyboardScalarActionMappingCfg,
    KeyboardScaleModifierMappingCfg,
)

KeyboardActionMappingCfg: TypeAlias = (
    KeyboardPoseActionMappingCfg | KeyboardPositionActionMappingCfg | KeyboardScalarActionMappingCfg
)


@configclass
class KeyboardControlCfg(TeleoperationControlCfg[KeyboardActionMappingCfg, KeyboardScaleModifierMappingCfg]):
    """Configuration for keyboard teleoperation."""

    # Expose the mapping configurations. Reduces the number of imports needed by
    # the user.
    PoseActionMappingCfg = KeyboardPoseActionMappingCfg
    PositionActionMappingCfg = KeyboardPositionActionMappingCfg
    ScalarActionMappingCfg = KeyboardScalarActionMappingCfg
    ScaleModifierMappingCfg = KeyboardScaleModifierMappingCfg

    @property
    @override
    def class_type(self) -> type[KeyboardControl]:
        return KeyboardControl

    def __post_init__(self):
        super().__post_init__()

        # Ensure mappings are declared correctly.
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, KeyboardActionMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, KeyboardScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard modifier mapping.")
