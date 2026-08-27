from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import Mapping


@configclass
class MappingCfg:
    """Base configuration for teleoperation mapping."""

    class_type: type[Mapping] = Mapping

    doc: str = MISSING


@configclass
class ScalarMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to a scalar."""


@configclass
class PositionMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to a position."""

    x: ScalarMappingCfg = MISSING
    y: ScalarMappingCfg = MISSING
    z: ScalarMappingCfg = MISSING


@configclass
class PoseMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to a position and rotation.

    The rotation using axis-angle representation (axis * angle).
    """

    pos_x: ScalarMappingCfg = MISSING
    pos_y: ScalarMappingCfg = MISSING
    pos_z: ScalarMappingCfg = MISSING

    rot_x: ScalarMappingCfg = MISSING
    rot_y: ScalarMappingCfg = MISSING
    rot_z: ScalarMappingCfg = MISSING


@configclass
class ModifierMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to a modifier."""

    mode: Literal["hold", "toggle"] = MISSING
    scaling: float = MISSING
