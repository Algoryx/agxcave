from agxcave.agxenvs.utils.configclass import configclass
from .control import TeleoperationControl
from .mapping_cfg import TeleoperationPositionMappingCfg, TeleoperationScalarMappingCfg


@configclass
class TeleoperationControlCfg:
    """Base configuration for teleoperation."""

    class_type: type[TeleoperationControl] = TeleoperationControl

    position_mappings: dict[str, TeleoperationPositionMappingCfg] = {}
    scalar_mappings: dict[str, TeleoperationScalarMappingCfg] = {}
