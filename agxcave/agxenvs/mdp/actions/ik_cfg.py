from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass


@configclass
class IKCfg:
    """Configuration for solving standard inverse kinematics.

    This configuration currently has no options. Its presence selects the
    full inverse-kinematics solver for task-space control.
    """


@configclass
class DifferentialIKCfg:
    """Configuration for Jacobian-based differential IK."""

    solver: Literal["pseudoinverse", "damped_least_squares"] = "damped_least_squares"
    """Differential IK solver."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")
