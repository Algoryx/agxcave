import math

from agxcave.agxenvs.utils.configclass import configclass

from .controller_base_cfg import JointControllerBaseCfg
from .controller_pd import DelayedImplicitJointController, IdealPDJointController, ImplicitJointController


@configclass
class IdealPDJointControllerCfg(JointControllerBaseCfg):
    """Configuration for an ideal PD controller."""

    class_type: type[IdealPDJointController] = IdealPDJointController


@configclass
class ImplicitJointControllerCfg(JointControllerBaseCfg):
    """Configuration for an implicit constraint based controller."""

    class_type: type[ImplicitJointController] = ImplicitJointController

    locked_at_zero_speed: bool | None = None
    """Motor spring locking applied at construction and reset.

    None preserves the setting on the actuator loaded from the model.
    Both True and False override the native model setting. True requires a
    Motor1D actuator. None and False also support position (LockController) actuators.
    """

    velocity_deadband: tuple[float, float] = (0.0, 0.0)
    """Finite (lower, upper) velocity interval containing zero (rad/s or m/s).

    Commands inside this inclusive interval become zero before velocity
    limiting and coordinate conversion. Commands outside it are unchanged.
    """

    effort_deadband: tuple[float, float] = (0.0, 0.0)
    """Finite (lower, upper) effort interval containing zero (Nm or N).

    Commands inside this inclusive interval become zero before coordinate
    conversion. Commands outside it are unchanged.
    """

    velocity_limits: tuple[float | None, float | None] = (None, None)
    """Inclusive (lower, upper) joint velocity bounds (rad/s or m/s).

    Specified bounds must be finite and contain zero: lower <= 0 <= upper.
    None leaves the corresponding side unbounded. Limits apply before
    coordinate conversion.
    """

    velocity_limit_stiffness: float | None = None
    """Stiffness of constraint enforcing the velocity limit.

    If None, the stiffness is AGX default.
    If the controller is velocity based, the stiffness will be be the same as the actuator constraint.
    """

    def validate(self) -> None:
        super().validate()
        if (
            len(self.velocity_deadband) != 2
            or not all(math.isfinite(value) for value in self.velocity_deadband)
            or not self.velocity_deadband[0] <= 0.0 <= self.velocity_deadband[1]
        ):
            raise ValueError("velocity_deadband must be a finite (lower, upper) interval containing zero")
        if (
            len(self.effort_deadband) != 2
            or not all(math.isfinite(value) for value in self.effort_deadband)
            or not self.effort_deadband[0] <= 0.0 <= self.effort_deadband[1]
        ):
            raise ValueError("effort_deadband must be a finite (lower, upper) interval containing zero")
        if len(self.velocity_limits) != 2:
            raise ValueError("velocity_limits must be a (lower, upper) interval")
        lower, upper = self.velocity_limits
        if lower is not None and (not math.isfinite(lower) or lower > 0.0):
            raise ValueError("velocity_limits lower bound must be finite and nonpositive when specified")
        if upper is not None and (not math.isfinite(upper) or upper < 0.0):
            raise ValueError("velocity_limits upper bound must be finite and nonnegative when specified")
        if self.velocity_limit_stiffness is not None and self.velocity_limit_stiffness <= 0.0:
            raise ValueError("velocity_limit_stiffness must be positive when specified")


@configclass
class DelayedImplicitJointControllerCfg(ImplicitJointControllerCfg):
    """Configuration for an implicit controller with command delay."""

    class_type: type[DelayedImplicitJointController] = DelayedImplicitJointController

    delay: float = 0.0
    """Duration in simulation seconds before commands become effective."""

    def validate(self) -> None:
        super().validate()
        if not math.isfinite(self.delay) or self.delay < 0:
            raise ValueError("delay must be non-negative and finite")
