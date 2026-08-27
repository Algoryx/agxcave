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

    class_type: type[KeyboardControl] = KeyboardControl  # pyright: ignore[reportIncompatibleVariableOverride]

    # Expose mapping configs for easy access.
    PoseMappingCfg = KeyboardPoseMappingCfg
    PositionMappingCfg = KeyboardPositionMappingCfg
    ScalarMappingCfg = KeyboardScalarMappingCfg
    ScaleModifierMappingCfg = KeyboardScaleModifierMappingCfg

    modifier_mappings: dict[str, KeyboardScaleModifierMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    scalar_mappings: dict[str, KeyboardScalarMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    task_space_mappings: dict[str, KeyboardPositionMappingCfg | KeyboardPoseMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        super().__post_init__()

        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, KeyboardScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard modifier mapping.")
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, KeyboardScalarMappingCfg):
                raise TypeError(f"Mapping {name} is not a keyboard scalar mapping.")
        for name, mapping in self.task_space_mappings.items():
            if not any((isinstance(mapping, KeyboardPoseMappingCfg), isinstance(mapping, KeyboardPositionMappingCfg))):
                raise TypeError(f"Mapping {name} is not a keyboard task-space mapping.")
