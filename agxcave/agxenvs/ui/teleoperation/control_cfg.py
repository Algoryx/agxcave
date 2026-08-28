from agxcave.agxenvs.utils.configclass import configclass
from .control import TeleoperationControl
from .mapping_cfg import (
    ActionMappingCfg,
    ScaleModifierMappingCfg,
)


@configclass
class TeleoperationControlCfg:
    """Base configuration for teleoperation."""

    class_type: type[TeleoperationControl] = TeleoperationControl

    action_mappings: dict[str, ActionMappingCfg] = {}
    modifier_mappings: dict[str, ScaleModifierMappingCfg] = {}

    def __post_init__(self):
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, ActionMappingCfg):
                raise TypeError(f"Mapping {name} is not an action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, ScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a modifier mapping.")
