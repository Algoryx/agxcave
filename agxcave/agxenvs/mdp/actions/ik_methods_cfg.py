from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .ik_methods import (
    BaseIKMethod,
    JacobianInverseMethod,
    PositionDifferentialIKMethod,
    PositionIKMethod,
    VelocityDifferentialIKMethod,
)


@configclass
class BaseIKMethodCfg(ConfigBase):
    """Base configuration for inverse kinematics methods."""

    class_type: type[BaseIKMethod] = MISSING


@configclass
class DifferentialIKMethodCfg(BaseIKMethodCfg):
    """Configure Jacobian-based differential inverse kinematics."""

    class_type: type[PositionDifferentialIKMethod | VelocityDifferentialIKMethod] = MISSING

    solver: JacobianInverseMethod = "damped_least_squares"
    """Method used to compute the inverse Jacobian."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """

    ignore_rotation: bool = False
    """Ignore rotational constraints and solve only with the translational Jacobian rows."""

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")


@configclass
class PositionIKMethodCfg(BaseIKMethodCfg):
    """Configure AGX's Orocos-based inverse-kinematics solver for pose targets."""

    class_type: type[PositionIKMethod] = PositionIKMethod


@configclass
class PositionDifferentialIKMethodCfg(DifferentialIKMethodCfg):
    """Configure differential inverse kinematics for pose targets."""

    class_type: type[PositionDifferentialIKMethod] = PositionDifferentialIKMethod


@configclass
class VelocityDifferentialIKMethodCfg(DifferentialIKMethodCfg):
    """Configure differential inverse kinematics for twist targets."""

    class_type: type[VelocityDifferentialIKMethod] = VelocityDifferentialIKMethod
