from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from numpy.polynomial import polynomial as poly

if TYPE_CHECKING:
    from .joint_mapping_cfg import JointMappingCfg, PolynomialJointMappingCfg


class JointMapping(ABC):
    """Converts a joint-space command to a directly actuated joint command."""

    actuator_joint: str

    @abstractmethod
    def __init__(self, cfg: JointMappingCfg) -> None:
        """Initialize the mapping from its configuration."""

    @abstractmethod
    def position(self, target: float) -> float:
        """Convert a position target for the commanded joint to the actuator target."""

    @abstractmethod
    def velocity(self, current_position: float, target: float) -> float:
        """Convert a velocity target using the commanded joint's current position.

        Args:
            current_position: Current position of the commanded joint.
            target: Velocity target for the commanded joint.

        Returns:
            Velocity target for the actuator joint.
        """


class PolynomialJointMapping(JointMapping):
    """Maps joint position and velocity targets through a polynomial."""

    def __init__(self, cfg: PolynomialJointMappingCfg) -> None:
        self.actuator_joint = cfg.actuator_joint
        self._position = poly.Polynomial(cfg.coefficients)
        self._derivative = self._position.deriv()

    def position(self, target: float) -> float:
        return float(self._position(target))

    def velocity(self, current_position: float, target: float) -> float:
        return float(self._derivative(current_position) * target)


class LookupTableJointMapping(JointMapping):
    """Placeholder for mappings defined by a lookup table."""


class AnalyticalJointMapping(JointMapping):
    """Placeholder for mappings defined by analytical expressions."""
