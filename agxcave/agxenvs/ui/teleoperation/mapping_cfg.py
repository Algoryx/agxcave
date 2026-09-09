from __future__ import annotations

from typing import TYPE_CHECKING, Generic, Literal, TypeVar, override

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .mapping import ActionMapping, Mapping, PoseActionMapping, PositionActionMapping, ScaleModifierMapping

if TYPE_CHECKING:
    from .control import MappingContext

# Define ScalarMappingCfgT as a type variable that is ScalarMappingCfg or a subclass thereof
# - a type variable is a type that is used with generics
# - it is invariant, meaning e.g. MappingCfg[SubClassOfScalarMappingCfg] is not valid where
#   MappingCfg[ScalarMappingCfg] is expected, and vice versa.
ScalarMappingCfgT = TypeVar("ScalarMappingCfgT", bound="ScalarActionMappingCfg")


@configclass
class MappingCfg:
    """Base configuration for mapping device inputs.

    A mapping is bound to one or more inputs on a device and is used to, e.g.,
    override an action.

    Each subclass of this base configuration should be subclassed for each
    supported device.
    """

    @property
    def class_type(self) -> type[Mapping[MappingCfg, MappingContext]]:
        return Mapping


@configclass
class ActionMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to actions.

    An action mapping overrides one or more values in the action vector.
    """

    @property
    @override
    def class_type(self) -> type[ActionMapping[ActionMappingCfg, MappingContext]]:
        return ActionMapping


@configclass
class ScalarActionMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a scalar action.

    A scalar action mapping only overrides a single value in the action vector.
    """


@configclass
class PositionActionMappingCfg(ActionMappingCfg, Generic[ScalarMappingCfgT]):
    """Base configuration for mapping to a position action.

    A position action mapping overrides three values in the action vector using
    scalar mappings, one for each degree of freedom.
    """

    x: ScalarMappingCfgT = MISSING
    y: ScalarMappingCfgT = MISSING
    z: ScalarMappingCfgT = MISSING

    @property
    @override
    def class_type(self) -> type[PositionActionMapping[PositionActionMappingCfg[ScalarMappingCfgT], MappingContext]]:
        return PositionActionMapping


@configclass
class PoseActionMappingCfg(PositionActionMappingCfg[ScalarMappingCfgT]):
    """Base configuration for mapping to a pose action.

    Extends the position action mapping with three rotational degrees of
    freedom. The rotation uses an axis-angle representation (axis * angle).
    """

    rot_x: ScalarMappingCfgT = MISSING
    rot_y: ScalarMappingCfgT = MISSING
    rot_z: ScalarMappingCfgT = MISSING

    @property
    @override
    def class_type(self) -> type[PoseActionMapping[PoseActionMappingCfg[ScalarMappingCfgT], MappingContext]]:
        return PoseActionMapping


@configclass
class ScaleModifierMappingCfg(MappingCfg):
    """Base configuration for mapping to a scale factor.

    A scale modifier mapping does not map to an action directly. Instead it
    affects a scale factor that is used by all action mappings.
    """

    mode: Literal["hold", "toggle"] = MISSING
    """Specifies the latching behavior of the modifier.

    - `hold`: the modifier is only active while the input is active.
    - `toggle`: the modifier state is inverted each time the input goes active.
    """
    scaling: float = MISSING
    """Scale factor to be applied while the modifier is active."""

    @property
    @override
    def class_type(self) -> type[ScaleModifierMapping[ScaleModifierMappingCfg, MappingContext]]:
        return ScaleModifierMapping
