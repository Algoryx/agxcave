from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import ActionMapping, Mapping, PoseMapping, PositionMapping, ScaleModifierMapping


@configclass
class MappingCfg:
    """Base configuration for teleoperation mapping."""

    class_type: type[Mapping] = Mapping

    doc: str = MISSING


@configclass
class ActionMappingCfg(MappingCfg):
    """Base class for mapping inputs to actions."""

    class_type: type[ActionMapping] = ActionMapping  # pyright: ignore[reportIncompatibleVariableOverride]


@configclass
class ScalarMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a scalar."""


@configclass
class PositionMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a position."""

    class_type: type[PositionMapping] = PositionMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: ScalarMappingCfg = MISSING
    y: ScalarMappingCfg = MISSING
    z: ScalarMappingCfg = MISSING


@configclass
class PoseMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a pose.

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
    """Base configuration for mapping to a scale factor.

    The scale factor applies to all action mappings.
    """

    class_type: type[ScaleModifierMapping] = ScaleModifierMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    mode: Literal["hold", "toggle"] = MISSING
    scaling: float = MISSING
