from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .ik_methods import (
    BaseIKMethod,
    HybridPositionIKMethod,
    HybridVelocityIKMethod,
    JacobianInverseMethod,
    PositionDifferentialIKMethod,
    PositionIKMethod,
    TaskSpaceComponent,
    VelocityDifferentialIKMethod,
)


@configclass
class BaseIKMethodCfg(ConfigBase):
    """Base configuration for inverse kinematics methods."""

    class_type: type[BaseIKMethod] = MISSING


@configclass
class DifferentialIKMethodCfg(BaseIKMethodCfg):
    """Configure Jacobian-based differential inverse kinematics."""

    class_type: type[
        PositionDifferentialIKMethod | VelocityDifferentialIKMethod | HybridPositionIKMethod | HybridVelocityIKMethod
    ] = MISSING

    solver: JacobianInverseMethod = "damped_least_squares"
    """Method used to compute the inverse Jacobian."""

    damping_coefficient: float = 0.1
    """Damping coefficient for ``"damped_least_squares"``.

    Ignored when ``solver`` is ``"pseudoinverse"``. Must be non-negative.
    """

    task_space_components: tuple[TaskSpaceComponent, ...] = ("linear", "angular")
    """Task-space components constrained by the differential IK solve."""

    def __post_init__(self) -> None:
        if self.damping_coefficient < 0.0:
            raise ValueError(f"damping_coefficient must be non-negative; got {self.damping_coefficient}.")
        if not self.task_space_components:
            raise ValueError("task_space_components must contain at least one component.")
        if len(set(self.task_space_components)) != len(self.task_space_components):
            raise ValueError("task_space_components must not contain duplicate components.")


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


@configclass
class HybridVelocityIKMethodCfg(DifferentialIKMethodCfg):
    """Configure mixed fixed-joint and differential task-space velocity IK."""

    class_type: type[HybridVelocityIKMethod] = HybridVelocityIKMethod


@configclass
class HybridPositionIKMethodCfg(DifferentialIKMethodCfg):
    """Configure mixed fixed-joint and differential task-space position IK."""

    class_type: type[HybridPositionIKMethod] = HybridPositionIKMethod
