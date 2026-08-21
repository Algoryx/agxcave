from agxcave.agxenvs.utils.configclass import configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import KeyboardPositionMappingCfg, KeyboardScalarKeyMappingCfg


@configclass
class KeyboardControlCfg(TeleoperationControlCfg):
    """Configuration for keyboard teleoperation."""

    class_type: type[KeyboardControl] = KeyboardControl  # pyright: ignore[reportIncompatibleVariableOverride]

    PositionMappingCfg = KeyboardPositionMappingCfg
    ScalarKeyMappingCfg = KeyboardScalarKeyMappingCfg

    position_mappings: dict[str, KeyboardPositionMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]
    scalar_mappings: dict[str, KeyboardScalarKeyMappingCfg] = {}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __post_init__(self):
        for name, mapping in self.position_mappings.items():
            if not isinstance(mapping, KeyboardPositionMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a position mapping.")
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, KeyboardScalarKeyMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a scalar mapping.")
