from __future__ import annotations

from typing import Literal

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .mapping import (
    ActionMapping,
    BinaryActionMapping,
    CylindricalActionMapping,
    Mapping,
    PoseActionMapping,
    PositionActionMapping,
    ScaleModifierMapping,
)


@configclass
class MappingCfg(ConfigBase):
    """Base configuration for mapping device inputs.

    A mapping is bound to one or more inputs on a device and is used to, e.g.,
    override an action.

    Each subclass of this base configuration should be subclassed for each
    supported device.
    """

    class_type: type[Mapping] = Mapping


@configclass
class ActionMappingCfg(MappingCfg):
    """Base configuration for mapping inputs to actions.

    An action mapping overrides one or more values in the action vector.
    """

    class_type: type[ActionMapping] = ActionMapping


@configclass
class ScalarActionMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a scalar action.

    A scalar action mapping only overrides a single value in the action vector.
    """


@configclass
class BinaryActionMappingCfg(ActionMappingCfg):
    """Toggle a latched -1/+1 command independently of scale modifiers."""

    class_type: type[BinaryActionMapping] = BinaryActionMapping

    initial_value: Literal[-1, 1] = 1
    """Command used on initialization and reset: -1 (close) or +1 (open)."""

    def validate(self):
        super().validate()
        if self.initial_value not in (-1, 1):
            raise ValueError("initial_value must be -1 or +1.")


@configclass
class PositionActionMappingCfg(ActionMappingCfg):
    """Base configuration for mapping to a position action.

    A position action mapping overrides three values in the action vector using
    scalar mappings, one for each degree of freedom.
    """

    class_type: type[PositionActionMapping] = PositionActionMapping

    x: ScalarActionMappingCfg = MISSING
    y: ScalarActionMappingCfg = MISSING
    z: ScalarActionMappingCfg = MISSING


@configclass
class CylindricalActionMappingCfg(ActionMappingCfg):
    """Map three scalar inputs to cylindrical position offsets or velocities.

    Position inputs are offsets from the measured ``[r, theta, z]``, including
    when the action expects absolute targets. Velocity inputs pass through.
    """

    class_type: type[CylindricalActionMapping] = CylindricalActionMapping

    r: ScalarActionMappingCfg = MISSING
    theta: ScalarActionMappingCfg = MISSING
    z: ScalarActionMappingCfg = MISSING


@configclass
class PoseActionMappingCfg(PositionActionMappingCfg):
    """Base configuration for mapping to a pose action.

    Extends the position action mapping with three rotational degrees of
    freedom. The rotation uses an axis-angle representation (axis * angle).
    """

    class_type: type[PoseActionMapping] = PoseActionMapping

    rot_x: ScalarActionMappingCfg = MISSING
    rot_y: ScalarActionMappingCfg = MISSING
    rot_z: ScalarActionMappingCfg = MISSING


@configclass
class ScaleModifierMappingCfg(MappingCfg):
    """Base configuration for mapping to a scale factor.

    A scale modifier mapping does not map to an action directly. Instead it
    affects a scale factor used by continuous action mappings. Binary mappings
    ignore this factor.
    """

    class_type: type[ScaleModifierMapping] = ScaleModifierMapping

    mode: Literal["hold", "toggle"] = MISSING
    """Specifies the latching behavior of the modifier.

    - `hold`: the modifier is only active while the input is active.
    - `toggle`: the modifier state is inverted each time the input goes active.
    """
    scaling: float = MISSING
    """Scale factor to be applied while the modifier is active."""
