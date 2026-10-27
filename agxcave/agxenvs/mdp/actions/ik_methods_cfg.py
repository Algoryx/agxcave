from agxcave.agxenvs.utils.configclass import MISSING, ConfigBase, configclass

from .ik_methods import (
    BaseIKMethod,
    BoomTipIKMethod,
    DifferentialIKMethod,
    JacobianInverseMethod,
    PositionIKMethod,
)


@configclass
class BaseIKMethodCfg(ConfigBase):
    """Base configuration for inverse kinematics methods."""

    class_type: type[BaseIKMethod] = MISSING


@configclass
class DifferentialIKMethodCfg(BaseIKMethodCfg):
    """Configure Jacobian-based differential inverse kinematics."""

    class_type: type[DifferentialIKMethod] = DifferentialIKMethod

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
    """Configure AGX's Orocos-based inverse-kinematics solver for pose targets."""

    class_type: type[PositionIKMethod] = PositionIKMethod


@configclass
class BoomTipIKMethodCfg(DifferentialIKMethodCfg):
    """Configure Jacobian-based differential inverse kinematics for boom-tip actions."""

    class_type: type[BoomTipIKMethod] = BoomTipIKMethod
