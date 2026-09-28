from typing import Literal

from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .ik_methods import (
    BaseDifferentialIKMethod,
    BaseIKMethod,
    PositionDifferentialIKMethod,
    PositionIKMethod,
    VelocityDifferentialIKMethod,
)


@configclass
class BaseIKMethodCfg[TargetT]:
    """Base class for inverse kinematics methods."""

    class_type: type[BaseIKMethod[TargetT]] = MISSING


@configclass
class BaseDifferentialIKMethodCfg[TargetT](BaseIKMethodCfg[TargetT]):
    """Configure Jacobian-based differential inverse kinematics."""

    class_type: type[BaseDifferentialIKMethod[TargetT]] = MISSING

    solver: Literal["pseudoinverse", "damped_least_squares"] = "damped_least_squares"
    """Method used to compute the inverse Jacobian."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")


@configclass
class PositionIKMethodCfg(BaseIKMethodCfg[AgxPose]):
    """Select full inverse kinematics for task-space control."""

    class_type: type[PositionIKMethod] = PositionIKMethod


@configclass
class PositionDifferentialIKMethodCfg(BaseDifferentialIKMethodCfg[AgxPose]):
    """Configure differential IK for pose targets."""

    class_type: type[PositionDifferentialIKMethod] = PositionDifferentialIKMethod


@configclass
class VelocityDifferentialIKMethodCfg(BaseDifferentialIKMethodCfg[AgxTwist]):
    """Configure differential IK that maps an end-effector twist to joint velocities."""

    class_type: type[VelocityDifferentialIKMethod] = VelocityDifferentialIKMethod
