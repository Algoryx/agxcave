from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .ik_methods import (
    BaseIKMethod,
    JacobianInverseMethod,
    PositionDifferentialIKMethod,
    PositionIKMethod,
    VelocityDifferentialIKMethod,
)


@configclass
class BaseIKMethodCfg:
    """Base class for inverse kinematics methods."""

    class_type: type[BaseIKMethod] = MISSING


@configclass
class DifferentialIKMethodCfg(BaseIKMethodCfg):
    """Configure Jacobian-based differential inverse kinematics."""

    class_type: type[PositionDifferentialIKMethod | VelocityDifferentialIKMethod] = PositionDifferentialIKMethod

    solver: JacobianInverseMethod = "damped_least_squares"
    """Method used to compute the inverse Jacobian."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")


@configclass
class PositionIKMethodCfg(BaseIKMethodCfg):
    """Select full inverse kinematics for task-space control."""

    class_type: type[PositionIKMethod] = PositionIKMethod


@configclass
class PositionDifferentialIKMethodCfg(DifferentialIKMethodCfg):
    """Configure differential IK for pose targets."""

    class_type: type[PositionDifferentialIKMethod] = PositionDifferentialIKMethod


@configclass
class VelocityDifferentialIKMethodCfg(DifferentialIKMethodCfg):
    """Configure differential IK for twist targets."""

    class_type: type[VelocityDifferentialIKMethod] = VelocityDifferentialIKMethod
