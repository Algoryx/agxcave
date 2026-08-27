from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import Mapping, PoseMapping, PositionMapping, ScaleModifierMapping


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

    class_type: type[PositionMapping] = PositionMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: ScalarMappingCfg = MISSING
    y: ScalarMappingCfg = MISSING
    z: ScalarMappingCfg = MISSING


@configclass
class PoseMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to a position and rotation.

    The rotation using axis-angle representation (axis * angle).
    """

    class_type: type[PoseMapping] = PoseMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    pos_x: ScalarMappingCfg = MISSING
    pos_y: ScalarMappingCfg = MISSING
    pos_z: ScalarMappingCfg = MISSING

    rot_x: ScalarMappingCfg = MISSING
    rot_y: ScalarMappingCfg = MISSING
    rot_z: ScalarMappingCfg = MISSING


@configclass
class ScaleModifierMappingCfg(MappingCfg):
    """Base configuration for mapping an input to scale all mappings."""

    class_type: type[ScaleModifierMapping] = ScaleModifierMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    mode: Literal["hold", "toggle"] = MISSING
    scaling: float = MISSING
