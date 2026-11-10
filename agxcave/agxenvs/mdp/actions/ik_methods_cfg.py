from agxcave.agxenvs.utils.agx_math import AgxPose
from agxcave.agxenvs.utils.configclass import MISSING, ConfigBase, configclass

from .ik_methods import BaseIKMethod, BoomTipIKMethod, DifferentialIKMethod, JacobianInverseMethod, PositionIKMethod
from .ik_objectives import IKObjective


@configclass
class BaseIKMethodCfg[TargetT](ConfigBase):
    """Configure a solver accepting the same target type as its action."""

    class_type: type[BaseIKMethod[TargetT]] = MISSING

    def validate_objective(self, objective: IKObjective[TargetT]) -> None:
        self.class_type.validate_objective(objective.type)


@configclass
class DifferentialIKMethodCfg[TargetT](BaseIKMethodCfg[TargetT]):
    """Numerical settings; the action owns target semantics and constraints."""

    class_type: type[DifferentialIKMethod[TargetT]] = DifferentialIKMethod
    solver: JacobianInverseMethod = "damped_least_squares"
    damping_coefficient: float = 0.1
    """Non-negative damping, ignored by the pseudoinverse solver."""

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")


@configclass
class PositionIKMethodCfg(BaseIKMethodCfg[AgxPose]):
    """Configure AGX's Orocos-based full-pose solver."""

    class_type: type[PositionIKMethod] = PositionIKMethod


@configclass
class BoomTipIKMethodCfg[TargetT](DifferentialIKMethodCfg[TargetT]):
    """Numerical settings for prescribed-slew objectives."""

    class_type: type[BoomTipIKMethod[TargetT]] = BoomTipIKMethod
