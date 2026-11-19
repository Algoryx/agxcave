from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Literal

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .joint_mapping import JointMapping, LookupTableJointMapping, PolynomialJointMapping


@configclass
class JointMappingCfg(ConfigBase):
    """Configuration for a mapping from a commanded joint to an actuator joint."""

    class_type: type[JointMapping] = MISSING
    """Runtime mapping implementation constructed by :class:`JointInterface`."""

    actuator_joint: str = MISSING


@configclass
class PolynomialJointMappingCfg(JointMappingCfg):
    """Configuration for a polynomial mapping from a commanded joint to an actuator joint."""

    class_type: type[JointMapping] = PolynomialJointMapping

    coefficients: tuple[float, ...] = MISSING


@configclass
class LookupTableJointMappingCfg(JointMappingCfg):
    """Configuration for a CSV mapping of joint positions and their derivatives.

    Column names refer to the CSV header. The derivative column contains the
    derivative of the tabulated actuator position with respect to joint position,
    in output units per input unit. All columns are interpolated linearly.
    """

    class_type: type[JointMapping] = LookupTableJointMapping

    csv_path: Path = MISSING
    """CSV file read once when constructing the mapping.

    The CSV must have a header and at least two rows with strictly increasing
    input positions.
    """

    input_column: str = "joint_position"
    output_column: str = "actuator_position"
    derivative_column: str = "derivative"

    output_scale: float = 1.0
    """Scale applied to tabulated positions and derivatives."""

    output_offset: float = 0.0
    """Offset added to scaled positions; velocities are unaffected."""

    out_of_range: Literal["error", "clamp"] = "error"
    """Reject queries outside the table, or use the nearest endpoint values.

    Clamped velocity queries use the endpoint derivative, not zero. This policy
    does not impose physical joint travel limits.
    """

    def validate(self) -> None:
        super().validate()
        columns = (self.input_column, self.output_column, self.derivative_column)
        if any(not isinstance(column, str) or len(column.strip()) == 0 for column in columns):
            raise ValueError("Lookup table column names must be nonempty strings.")
        if len(set(columns)) != len(columns):
            raise ValueError("Lookup table column names must be distinct.")
        if not isfinite(self.output_scale) or self.output_scale == 0.0:
            raise ValueError("Lookup table output_scale must be finite and nonzero.")
        if not isfinite(self.output_offset):
            raise ValueError("Lookup table output_offset must be finite.")
        if self.out_of_range not in ("error", "clamp"):
            raise ValueError("Lookup table out_of_range must be 'error' or 'clamp'.")
