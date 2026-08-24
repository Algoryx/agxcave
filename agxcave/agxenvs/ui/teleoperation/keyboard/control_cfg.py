from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import (
    KeyboardPoseMappingCfg,
    KeyboardPositionMappingCfg,
    KeyboardScalarKeyMappingCfg,
    KeyboardScaleModifierKeyMappingCfg,
)


@configclass
class KeyboardControlCfg(TeleoperationControlCfg):
    """Configuration for keyboard teleoperation."""

    class_type: type[KeyboardControl] = KeyboardControl  # pyright: ignore[reportIncompatibleVariableOverride]

    PoseMappingCfg = KeyboardPoseMappingCfg
    PositionMappingCfg = KeyboardPositionMappingCfg
    ScalarKeyMappingCfg = KeyboardScalarKeyMappingCfg
    ScaleModifierKeyMappingCfg = KeyboardScaleModifierKeyMappingCfg

    modifier_mappings: dict[str, KeyboardScaleModifierKeyMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    pose_mappings: dict[str, KeyboardPoseMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    position_mappings: dict[str, KeyboardPositionMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    scalar_mappings: dict[str, KeyboardScalarKeyMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, KeyboardScaleModifierKeyMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a modifier mapping.")
        for name, mapping in self.pose_mappings.items():
            if not isinstance(mapping, KeyboardPoseMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a position mapping.")
        for name, mapping in self.position_mappings.items():
            if not isinstance(mapping, KeyboardPositionMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a position mapping.")
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, KeyboardScalarKeyMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a scalar mapping.")
