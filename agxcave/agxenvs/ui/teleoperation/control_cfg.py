from agxcave.agxenvs.utils.configclass import configclass
from .control import TeleoperationControl
from .mapping_cfg import (
    TeleoperationModifierMappingCfg,
    TeleoperationPoseMappingCfg,
    TeleoperationPositionMappingCfg,
    TeleoperationScalarMappingCfg,
)


@configclass
class TeleoperationControlCfg:
    """Base configuration for teleoperation."""

    class_type: type[TeleoperationControl] = TeleoperationControl

    modifier_mappings: dict[str, TeleoperationModifierMappingCfg] = {}
    pose_mappings: dict[str, TeleoperationPoseMappingCfg] = {}
    position_mappings: dict[str, TeleoperationPositionMappingCfg] = {}
    scalar_mappings: dict[str, TeleoperationScalarMappingCfg] = {}
