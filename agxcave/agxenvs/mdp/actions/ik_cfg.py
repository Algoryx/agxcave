from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass


@configclass
class IKCfg:
    """Select full inverse kinematics for task-space control.

    This solver configuration currently has no options.
    """


@configclass
class DifferentialIKCfg:
    """Configure Jacobian-based differential inverse kinematics."""

    solver: Literal["pseudoinverse", "damped_least_squares"] = "damped_least_squares"
    """Method used to compute the inverse Jacobian."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """
