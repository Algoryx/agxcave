from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import TeleoperationMapping


@configclass
class TeleoperationMappingCfg:
    """Base configuration for teleoperation mapping."""

    class_type: type[TeleoperationMapping] = TeleoperationMapping

    doc: str = MISSING


@configclass
class TeleoperationScalarMappingCfg(TeleoperationMappingCfg):
    """Base configuration for teleoperation mapping to a scalar."""


@configclass
class TeleoperationPositionMappingCfg(TeleoperationMappingCfg):
    """Base configuration for teleoperation mapping to a position."""


@configclass
class TeleoperationPoseMappingCfg(TeleoperationMappingCfg):
    """Base configuration for teleoperation mapping to a 6-DOF pose."""


@configclass
class TeleoperationModifierMappingCfg(TeleoperationMappingCfg):
    """Base configuration for teleoperation mapping to a modifier."""
