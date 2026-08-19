from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import KeyboardMappingCfg, KeyboardPositionKeyMappingCfg, KeyboardScalarKeyMappingCfg


@configclass
class KeyboardControlCfg(TeleoperationControlCfg):
    """Configuration for keyboard teleoperation."""

    class_type: type[KeyboardControl] = KeyboardControl  # pyright: ignore[reportIncompatibleVariableOverride]

    PositionKeyMappingCfg = KeyboardPositionKeyMappingCfg
    ScalarKeyMappingCfg = KeyboardScalarKeyMappingCfg

    position_mappings: dict[str, KeyboardPositionKeyMappingCfg] = {}
    scalar_mappings: dict[str, KeyboardScalarKeyMappingCfg] = {}

    def __post_init__(self):
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, KeyboardScalarKeyMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a scalar mapping.")
        for name, mapping in self.position_mappings.items():
            if not isinstance(mapping, KeyboardPositionKeyMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a position mapping.")
