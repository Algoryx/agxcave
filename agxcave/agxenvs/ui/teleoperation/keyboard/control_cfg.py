from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .mapping_cfg import KeyboardMappingCfg, KeyboardScalarKeyMappingCfg


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard teleoperation."""

    ScalarKeyMappingCfg = KeyboardScalarKeyMappingCfg

    scalar_mappings: dict[str, KeyboardMappingCfg] = MISSING

    def __post_init__(self):
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, KeyboardMappingCfg):
                raise TypeError(f"Keyboard mapping {name} is not a scalar mapping.")
