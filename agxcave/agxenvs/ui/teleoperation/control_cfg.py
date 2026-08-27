from agxcave.agxenvs.utils.configclass import configclass
from .control import TeleoperationControl
from .mapping_cfg import (
    PoseMappingCfg,
    PositionMappingCfg,
    ScalarMappingCfg,
    ScaleModifierMappingCfg,
)


@configclass
class TeleoperationControlCfg:
    """Base configuration for teleoperation."""

    class_type: type[TeleoperationControl] = TeleoperationControl

    modifier_mappings: dict[str, ScaleModifierMappingCfg] = {}
    scalar_mappings: dict[str, ScalarMappingCfg] = {}
    task_space_mappings: dict[str, PositionMappingCfg | PoseMappingCfg] = {}

    def __post_init__(self):
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, ScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a modifier mapping.")
        for name, mapping in self.scalar_mappings.items():
            if not isinstance(mapping, ScalarMappingCfg):
                raise TypeError(f"Mapping {name} is not a scalar mapping.")
        for name, mapping in self.task_space_mappings.items():
            if not any((isinstance(mapping, PoseMappingCfg), isinstance(mapping, PositionMappingCfg))):
                raise TypeError(f"Mapping {name} is not a task-space mapping.")
