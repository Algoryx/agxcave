from __future__ import annotations

from typing import TYPE_CHECKING, Literal, override

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import ActionMapping, Mapping, PoseMapping, PositionMapping, ScaleModifierMapping

if TYPE_CHECKING:
    from .control import MappingContext


@configclass
class MappingCfg:
    """Base configuration for teleoperation mapping."""

    doc: str = MISSING

    @property
    def class_type(self) -> type[Mapping[MappingCfg, MappingContext]]:
        return Mapping


@configclass
class ActionMappingCfg(MappingCfg):
    """Base class for mapping inputs to actions."""

    @property
    @override
    def class_type(self) -> type[ActionMapping[ActionMappingCfg, MappingContext]]:
        return ActionMapping


@configclass
class ScalarMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a scalar."""


@configclass
class PositionMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a position."""

    x: ScalarMappingCfg = MISSING
    y: ScalarMappingCfg = MISSING
    z: ScalarMappingCfg = MISSING

    @property
    @override
    def class_type(self) -> type[PositionMapping[PositionMappingCfg, MappingContext]]:
        return PositionMapping


@configclass
class PoseMappingCfg(PositionMappingCfg):
    """Base configuration for mapping to a pose.

    The rotation using axis-angle representation (axis * angle).
    """

    rot_x: ScalarMappingCfg = MISSING
    rot_y: ScalarMappingCfg = MISSING
    rot_z: ScalarMappingCfg = MISSING

    @property
    @override
    def class_type(self) -> type[PoseMapping[PoseMappingCfg, MappingContext]]:
        return PoseMapping


@configclass
class ScaleModifierMappingCfg(MappingCfg):
    """Base configuration for mapping to a scale factor.

    The scale factor applies to all action mappings.
    """

    mode: Literal["hold", "toggle"] = MISSING
    scaling: float = MISSING

    @property
    @override
    def class_type(self) -> type[ScaleModifierMapping[ScaleModifierMappingCfg, MappingContext]]:
        return ScaleModifierMapping
