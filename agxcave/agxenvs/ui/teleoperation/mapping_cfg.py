from __future__ import annotations

from typing import TYPE_CHECKING, Generic, Literal, TypeVar, override

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import ActionMapping, Mapping, PoseMapping, PositionMapping, ScaleModifierMapping

if TYPE_CHECKING:
    from .control import MappingContext

ScalarMappingCfgT = TypeVar("ScalarMappingCfgT", bound="ScalarMappingCfg")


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
class PositionMappingCfg(ActionMappingCfg, Generic[ScalarMappingCfgT]):
    """Base configuration for mapping to a position."""

    x: ScalarMappingCfgT = MISSING
    y: ScalarMappingCfgT = MISSING
    z: ScalarMappingCfgT = MISSING

    @property
    @override
    def class_type(self) -> type[PositionMapping[PositionMappingCfg[ScalarMappingCfgT], MappingContext]]:
        return PositionMapping


@configclass
class PoseMappingCfg(PositionMappingCfg[ScalarMappingCfgT]):
    """Base configuration for mapping to a pose.

    The rotation using axis-angle representation (axis * angle).
    """

    rot_x: ScalarMappingCfgT = MISSING
    rot_y: ScalarMappingCfgT = MISSING
    rot_z: ScalarMappingCfgT = MISSING

    @property
    @override
    def class_type(self) -> type[PoseMapping[PoseMappingCfg[ScalarMappingCfgT], MappingContext]]:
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
