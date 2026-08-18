from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..control_cfg import TeleoperationControlCfg
from .control import KeyboardControl
from .mapping_cfg import KeyboardMappingCfg, KeyboardScalarKeyMappingCfg


@configclass
class KeyboardControlCfg(TeleoperationControlCfg):
    """Configuration for keyboard teleoperation."""

    class_type: type[KeyboardControl] = KeyboardControl  # pyright: ignore[reportIncompatibleVariableOverride]

    ScalarKeyMappingCfg = KeyboardScalarKeyMappingCfg

    scalar_mappings: dict[str, KeyboardMappingCfg] = MISSING

    def __post_init__(self):
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, KeyboardMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a scalar mapping.")
