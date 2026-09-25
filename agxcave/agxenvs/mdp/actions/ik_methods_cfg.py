from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass

from .ik_methods import (
    BaseIKMethod,
    PositionDifferentialIKMethod,
    PositionIKMethod,
    VelocityDifferentialIKMethod,
)


@configclass
class BaseIKMethodCfg:
    """Base class for inverse kinematics methods."""

    class_type: type[BaseIKMethod] = BaseIKMethod


@configclass
class PositionIKMethodCfg(BaseIKMethodCfg):
    """Select full inverse kinematics for task-space control."""

    class_type: type[PositionIKMethod] = PositionIKMethod


@configclass
class DifferentialIKMethodCfg(BaseIKMethodCfg):
    """Configure Jacobian-based differential inverse kinematics."""

    class_type: type[PositionDifferentialIKMethod | VelocityDifferentialIKMethod] = PositionDifferentialIKMethod

    solver: Literal["pseudoinverse", "damped_least_squares"] = "damped_least_squares"
    """Method used to compute the inverse Jacobian."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")
